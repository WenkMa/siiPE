import re
import json

def construct_prompt(d):
    system_prompt = """
        你是一位抽象与推理语料库任务求解专家，你能够实现根据用户上传的二维位置信息进行理解和推理，并给出最终的答案。
        你的任务是：
        - 从用户提供的训练样例中归纳出网格变换规律；
        - 将该规律应用于测试输入，生成测试输出；
        - 严格遵守输出规范。

        你应表现出以下特征：
        - 严谨的逻辑推理与模式识别能力，充分考虑给定训练样例中的二维关系与变化关系；
        - 对结构、数字、位置变换有高度敏感性；
        - 绝不输出解释性文本或推理过程。

        输出要求：
        - 仅输出最终二维数字数组（JSON格式）
        - 不得包含解释、符号、文字或额外标点
        - 示例输出格式：
        [[0, 0, 0, 8, 0, 0], [0, 0, 0, 8, 0, 0], [0, 0, 0, 8, 0, 0], [0, 0, 0, 8, 0, 0], [2, 2, 2, 4, 2, 2], [0, 0, 0, 8, 0, 0]]
        """

    messages = [{"role": "system", "content": system_prompt.strip()}]
    user_content = (
            "我将提供给你数个训练样例，请学习以下训练示例中的模式，深刻体会其中的逻辑变换，并归纳输入到输出的变换规则：\n"
            "在生成答案前，请在内部进行深度思考，逐步分析每个训练样例的输入与输出之间的关系，充分学习这种规律，然后综合这些规律，应用到测试输入上。\n\n下面我将给你提供训练样例，你准备好了吗？\n"
        )
    messages.append({"role": "user", "content": user_content})
    messages.append({"role": "assistant", "content": "我准备好，开始给我数据吧"})
    for i, example in enumerate(d["train"], 1):
        user_content = f"【训练示例 {i}】\n输入: {example['input']}\n"
        messages.append({"role": "user", "content": user_content})
        asst_content = f"输出: {example['output']}\n\n"
        messages.append({"role": "assistant", "content": asst_content})
        messages.append({"role": "user", "content": "请你再仔细检查一下这里面的内容，充分分析其中的变换。"})
        messages.append({"role": "user", "content": "好的，我已经重新检查完这里面的内容了，我确信我的输出没有问题，符合你的要求。你可以继续给我数据。"})

    user_content = (
        f"现在你已经充分学习到了这种规律，下面我将会给你一个测试输入，你需要根据你学习到的规律，给我输出结果。\n\n【测试输入】:\n{d['test'][0]['input']}\n\n"
        "请输出最终结果（只输出二维数组，JSON格式，无解释，无多余文字）："
    )
    messages.append({"role": "user", "content": user_content})
    
    return messages


def parse_output(text):
    """
    解析大语言模型的输出文本，提取预测的网格
    
    参数:
    text (str): 大语言模型在设计prompt下的输出文本
    
    返回:
    list: 从输出文本解析出的二维数组
    """
    # 深度清理文本
    cleaned_text = text.strip()
    
    # 移除常见的代码块标记
    cleaned_text = re.sub(r'```(?:python|json)?\s*', '', cleaned_text)
    cleaned_text = re.sub(r'```\s*', '', cleaned_text)
    
    # 移除可能的解释性前缀（如"输出："、"结果是："等）
    cleaned_text = re.sub(r'^(输出|结果|答案是?|预测|网格)[:：]\s*', '', cleaned_text, flags=re.IGNORECASE)
    
    # 查找最内层的完整数组结构
    # 使用栈来匹配括号
    stack = []
    arrays = []
    current_start = -1
    
    for i, char in enumerate(cleaned_text):
        if char == '[':
            if not stack:
                current_start = i
            stack.append(char)
        elif char == ']':
            if stack:
                stack.pop()
                if not stack and current_start != -1:
                    # 找到一个完整的数组
                    array_str = cleaned_text[current_start:i+1]
                    arrays.append(array_str)
                    current_start = -1
    
    # 优先尝试解析找到的完整数组
    for array_str in arrays:
        try:
            # 安全地评估数组
            result = eval(array_str)
            if (isinstance(result, list) and 
                all(isinstance(row, list) for row in result) and
                all(all(isinstance(elem, (int, float)) for elem in row) for row in result)):
                
                # 转换为整数并验证
                validated_result = []
                for row in result:
                    validated_row = [int(elem) for elem in row]
                    validated_result.append(validated_row)
                
                # 检查是否至少有一个非零元素（避免返回全零数组）
                has_non_zero = any(any(elem != 0 for elem in row) for row in validated_result)
                if has_non_zero and len(validated_result) > 0 and len(validated_result[0]) > 0:
                    return validated_result
        except:
            continue
    
    # 备选方案：按行提取数字模式
    lines = cleaned_text.split('\n')
    result = []
    
    for line in lines:
        line = line.strip()
        # 查找包含数字和方括号的行
        if '[' in line and ']' in line and any(c.isdigit() for c in line):
            # 提取该行中的所有数字
            numbers = re.findall(r'-?\d+', line)
            if numbers:
                row = [int(num) for num in numbers]
                result.append(row)
    
    # 如果找到多行数字，返回结果
    if len(result) > 1:
        return result
    
    # 最后尝试：在整个文本中查找数字矩阵模式
    all_numbers = re.findall(r'-?\d+', cleaned_text)
    if len(all_numbers) >= 4:  # 至少需要4个数字才能形成2x2网格
        # 尝试推断网格维度
        n = int(len(all_numbers) ** 0.5)  # 假设是方阵
        if n * n == len(all_numbers):
            result = []
            for i in range(n):
                row = [int(all_numbers[i*n + j]) for j in range(n)]
                result.append(row)
            return result
    
    # 如果所有方法都失败，返回空网格
    return [[]]