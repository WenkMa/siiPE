import json
import os
import time
from datetime import datetime
from openai import OpenAI
from utils import construct_prompt, parse_output
import argparse
def calculate_accuracy_for_sample(predicted_list, ground_truth):
    """计算单样本准确率（完全匹配返回1.0）"""
    if not predicted_list or not isinstance(predicted_list, list):
        return 0.0
    if len(predicted_list) != len(ground_truth):
        return 0.0
    for pr, gt in zip(predicted_list, ground_truth):
        if len(pr) != len(gt):
            return 0.0
        for a, b in zip(pr, gt):
            if int(a) != int(b):
                return 0.0
    return 1.0
def validate_grid_structure(grid):
    """验证网格结构是否为规则二维数组"""
    if not grid or not isinstance(grid, list):
        return False
    if not all(isinstance(r, list) for r in grid):
        return False
    row_lens = [len(r) for r in grid]
    return len(set(row_lens)) == 1 and all(isinstance(v, (int, float)) for row in grid for v in row)
def save_result_to_file(file_path, lines):
    """批量保存日志"""
    with open(file_path, "a", encoding="utf-8") as f:
        if isinstance(lines, list):
            f.writelines([l + "\n" for l in lines])
        else:
            f.write(lines + "\n")


def main():
    parser = argparse.ArgumentParser(description='Run ARC evaluation with DeepSeek v3.2')
    parser.add_argument('--num_epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--api_key', type=str, default="******************", help='OpenAI API key')
    parser.add_argument('--base_url', type=str, default='https://api.deepseek.com', help='API base URL')
    parser.add_argument('--model_name', type=str, default='deepseek-chat', help='Model name')
    parser.add_argument('--temperature', type=float, default=1.0, help='Temperature (建议测试时设为0.0)')
    parser.add_argument('--max_retries', type=int, default=3, help='最大重试次数')
    parser.add_argument('--delay', type=float, default=1.5, help='请求间隔秒数')
    parser.add_argument('--output_dir', type=str, default='results', help='结果保存目录')
    parser.add_argument('--val_path', type=str, default='val.jsonl', help='验证集路径')
    args = parser.parse_args()

    # === 初始化环境 ===
    if not args.api_key:
        raise ValueError("❌ 缺少 --api_key，请通过命令行或环境变量传入。")

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    txt_path = os.path.join(args.output_dir, f"arc_results_{timestamp}.txt")
    json_path = os.path.join(args.output_dir, f"arc_results_{timestamp}.json")

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    with open(args.val_path, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f]


    # === 主循环 ===
    for epoch in range(args.num_epochs):
        total_acc = 0
        header = f"\n{'='*30}\n▶ Epoch {epoch+1}/{args.num_epochs}\n{'='*30}"
        print(header)
        save_result_to_file(txt_path, header)

        for idx, sample in enumerate(samples, start=1):
            sample_id = sample.get('user_id', f'sample_{idx}')
            messages = construct_prompt(sample)
            retries = 0
            response_text = ""

            # === 调用 + 重试机制 ===
            while retries < args.max_retries:
                try:
                    resp = client.chat.completions.create(
                        model=args.model_name,
                        messages=messages,
                        stream=False,
                        temperature=args.temperature,
                        max_tokens=8000,
                    )
                    # print(f"✅ 响应: {resp.choices[0].message}")
                    response_text = resp.choices[0].message.content.strip()
                    
                    break
                except Exception as e:
                    retries += 1
                    print(f"⚠️ 第 {retries}/{args.max_retries} 次重试: {e}")
                    time.sleep(args.delay)

            # === 输出解析 ===
            predicted = parse_output(response_text)
            gt = sample["test"][0]["output"]
            acc = calculate_accuracy_for_sample(predicted, gt)

            # === 计算规格 ===
            pred_h = len(predicted)
            pred_w = len(predicted[0]) if predicted and isinstance(predicted[0], list) else 0
            gt_h = len(gt)
            gt_w = len(gt[0]) if gt and isinstance(gt[0], list) else 0

            pred_shape = f"[{pred_h}x{pred_w}]"
            gt_shape = f"[{gt_h}x{gt_w}]"

            # === 记录日志 ===
            status = "✅" if acc == 1.0 else "❌"
            lines = [
                f"\n[{idx}/{len(samples)}] {status} ID={sample_id} | ACC={acc:.3f}",
                f"预测结果: {predicted} {pred_shape}",
                f"真实答案: {gt} {gt_shape}",
                f"响应: {response_text}",
            ]
            # print("\n".join(lines))
            save_result_to_file(txt_path, lines)

            # === 累积结果 ===
            total_acc += acc

            # time.sleep(args.delay)

        epoch_avg = total_acc / len(samples)
        epoch_line = f"\n💡 Epoch {epoch+1} 平均准确率: {epoch_avg:.4f}"
        print(epoch_line)
        save_result_to_file(txt_path, epoch_line)

    print(f"\n✅ 所有结果已保存至：\nTXT: {txt_path}\nJSON: {json_path}")


if __name__ == "__main__":
    main()
