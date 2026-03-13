import torch
import torch_npu
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import uvicorn
import json
import re

# ================= 配置 =================
MODEL_PATH = "./models"

# 简化的 Schema 定义 (实际使用时请替换为你真实的表结构)
DATABASE_SCHEMA = """
[表名: sc_gsxqyszbb_a] (含义: 公司新签预算指标表)
   - 包含字段: company_name (公司名称), annual_target (年度指标), bnwc (本年完成金额), ysje (预算金额), create_time (创建时间)

[表名: zj_clhtwjsjcsjb_b] (含义: 承揽合同详情表)
   - 包含字段: gcmc (工程名称), ssdw (实施单位), clhtmc (合同名称), clhtje (承揽合同金额), xmlx (项目类型), jhkgsj (计划开工), sjwcsj (实际完工), xmzt (项目状态), yzdwqc (业主单位)

[表名: zj_gclcghtjsjcsjb_b] (含义: 采购合同详情表)
   - 包含字段: gclcghtmc (采购合同名称), fbdwmc (分包单位), cghtlx (合同类型), cghtje (采购合同金额), yfkje (已付款金额), wgrq (完工日期), ssdw (实施单位)

[表名: zj_xmzjjyqkb_b] (含义: 项目基本信息与造价明细表)
   - 包含字段: xmmc (项目名称), xmzrr (项目经理/责任人), xmzt (项目状态), xmszsf (所在省), xmszcs (所在市), rkhtje (入口合同金额), yjcb (预计成本), yjsy (预计收益), yjjsje (预计结算金额)
"""
# =======================================

app = FastAPI(title="智能问数 Agent")

print("正在加载模型到 NPU...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="npu",
    trust_remote_code=True
).eval()
print("✅ 模型加载完成")

# Modified ✅
class QueryRequest(BaseModel):
    query: str
    # 增加 history 字段，默认为空列表
    # 格式示例: [{"role": "user", "content": "A项目预算多少"}, {"role": "assistant", "content": "{...json...}"}]
    history: list = []

def clean_json_output(text):
    """
    清洗模型输出，提取 JSON 部分
    模型有时候会输出 ```json ... ```，需要去掉
    """
    # 尝试找到第一个 { 和最后一个 }
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return match.group(0)
    return text

@app.post("/ask_data")
async def ask_data(request: QueryRequest):
    # 1. 构建 Prompt
    system_text = f"""
你是一个精通达梦数据库(兼容MySQL语法)的智能数据专家。请根据【数据库表结构】判断用户意图并生成 JSON。

【数据库表结构】：
{DATABASE_SCHEMA}

【表使用指南（核心业务逻辑）】：
1. 查 **公司年度预算/指标** -> 请查询 [sc_gsxqyszbb_a] (公司新签预算指标表)
2. 查 **承揽合同/施工合同** -> 请查询 [zj_clhtwjsjcsjb_b] (承揽合同未结算详情表)
3. 查 **采购合同/分包** -> 请查询 [zj_gclcghtjsjcsjb_b] (工程类采购合同详情表)
4. 查 **项目基本信息/项目经理/项目状态/造价** -> 请查询 [zj_xmzjjyqkb_b] (项目造价经营情况明细表)
5. 注意：请优先查询以 `_b` 结尾的详情表，通常包含了具体的金额、名称和日期。

【输出严格要求】：
1. 务必只返回一个 JSON 字符串，不要Markdown格式。
2. 字段说明：
   - "action_type": "sql" (查数据) 或 "chat" (闲聊/无法回答)。
   - "sql": 生成的 SQL 语句。**字符串比较必须使用 LIKE '%关键词%'**。
   - "thought": 简述你的思考过程（选了哪张表，对应哪个字段）。
   - "content": 如果是 chat，填回复内容；如果是 sql，留空。

【少样本学习 (Few-Shot Examples)】：

示例 1 (查项目):
用户: "帮我查一下'南京地铁'项目的项目经理和目前的状态"
JSON: {{"thought": "关键词'南京地铁'是项目名称(xmmc)，查项目信息表(zj_xmzjjyqkb_b)，字段取xmmc, xmzrr(责任人/经理), xmzt(状态)", "action_type": "sql", "sql": "SELECT xmmc, xmzrr, xmzt FROM zj_xmzjjyqkb_b WHERE xmmc LIKE '%南京地铁%';", "content": ""}}

示例 2 (查合同金额):
用户: "统计一下所有'劳务分包'类型的采购合同金额总和"
JSON: {{"thought": "查采购合同(zj_gclcghtjsjcsjb_b)，条件是合同类型(cghtlx)包含'劳务分包'，计算金额(cghtje)总和", "action_type": "sql", "sql": "SELECT SUM(cghtje) FROM zj_gclcghtjsjcsjb_b WHERE cghtlx LIKE '%劳务分包%';", "content": ""}}

示例 3 (查预算):
用户: "查一下'五矿'公司的年度指标是多少"
JSON: {{"thought": "查预算指标(sc_gsxqyszbb_a)，条件是公司名称(company_name)包含'五矿'，取年度指标(annual_target)", "action_type": "sql", "sql": "SELECT company_name, annual_target FROM sc_gsxqyszbb_a WHERE company_name LIKE '%五矿%';", "content": ""}}

示例 4 (闲聊):
用户: "你好，最近怎么样？"
JSON: {{"thought": "用户在打招呼，无需查询数据库", "action_type": "chat", "sql": "", "content": "您好！我是您的经营数据助手。您可以问我关于项目造价、合同金额或预算指标的问题。"}}
"""
    
    # 构建带上下文的消息列表
    messages = [{"role": "system", "content": system_text}]

    # 将前端传来的历史记录追加进去
    if request.history:
        messages.extend(request.history)

    # 最后追加当前用户的问题
    messages.append({"role": "user", "content": request.query})
    
    # 2. 模型推理
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # 【修改点 1】同时获取 input_ids 和 attention_mask
    model_inputs = tokenizer([text], return_tensors="pt").to("npu")
    
    # 获取输入长度用于后续截断
    input_len = model_inputs.input_ids.shape[1]

    # 【修改点 2】在 generate 时传入 attention_mask
    generated_ids = model.generate(
        input_ids=model_inputs.input_ids,
        attention_mask=model_inputs.attention_mask,  # <--- 加上这一行
        max_new_tokens=512,
        temperature=0.1
    )
    
    # 3. 截取新生成的 Token
    generated_ids = generated_ids[:, input_len:]
    
    # 4. 解码
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    # 去掉 Prompt 部分，只取回答
    # 注意：这里需要根据实际生成情况截取，通常 Qwen 会直接接在后面
    # 简单的做法是取 system_prompt 之后的内容，或者直接解析整个 response
    # 为了保险，我们直接从 response 里找 JSON
    
    try:
        # 有时候 tokenizer.batch_decode 会包含 prompt，需要把 prompt 切掉
        # 更加稳妥的方法是只看 generated_ids 的新增部分，但在 API 里为了简单直接做正则提取
        json_str = clean_json_output(response)
        result = json.loads(json_str)
        
        return {
            "status": "success",
            "data": result
        }
    except json.JSONDecodeError:
        # 如果模型抽风没返回 JSON，做兜底处理
        return {
            "status": "error",
            "message": "Model format error",
            "raw_response": response
        }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)