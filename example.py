import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    path = os.path.expanduser("/data/users/wangpengcheng/models/Qwen3-0.6B/")
    # path = os.path.expanduser("/home/ubuntu/models/Qwen/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    # prompts = [
    #     "introduce yourself",
    #     # "list all prime numbers within 100",
    # ] * 1

    prompts = [
        "请做一个1000字的自我介绍",
        # "一篇1000字的作文",
        # "list all prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,  # 只应用对话模板，不进行tokenize
            add_generation_prompt=True,
            enable_thinking=True,  # 是否启用思考
        )
        for prompt in prompts
    ]
    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
