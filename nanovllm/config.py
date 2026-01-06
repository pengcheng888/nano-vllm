import os
from dataclasses import dataclass
from transformers import AutoConfig

# 明晰： 接口 -> 调度 -> 计算

# dataclass: 数据类，用于定义数据结构
# 就不用写init方法了
# 而且会自动生成__post_init__方法，用于初始化数据
# 而且会自动生成__repr__方法，用于打印数据
# 而且会自动生成__eq__方法，用于比较数据
# 而且会自动生成__hash__方法，用于哈希数据
# 而且会自动生成__str__方法，用于字符串化数据
# 而且会自动生成__iter__方法，用于迭代数据
# 而且会自动生成__len__方法，用于长度数据
# 而且会自动生成__getitem__方法，用于获取数据
# 而且会自动生成__setitem__方法，用于设置数据
# 而且会自动生成__delitem__方法，用于删除数据


@dataclass
class Config:
    model: str  # 模型路径
    max_num_batched_tokens: int = 16384  # 一个batch中最大的token数量
    max_num_seqs: int = 512  # 并发的最大sequence数量
    max_model_len: int = 4096  # 模型能处理的seq长度
    gpu_memory_utilization: float = 0.9  #  GPU内存利用率
    tensor_parallel_size: int = 1  # 张量并行大小
    enforce_eager: bool = False  # 为 True 时，禁用 CUDA graph
    hf_config: AutoConfig | None = None  #  HuggingFace的config.json
    eos: int = -1  # 结束token
    kvcache_block_size: int = 256  # KV分配时的Block大小
    num_kvcache_blocks: int = -1  # KV缓存块的总数量，根据GPU内存和模型大小自动计算

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(
            self.max_model_len, self.hf_config.max_position_embeddings
        )
        assert self.max_num_batched_tokens >= self.max_model_len


if __name__ == "__main__":
    config = Config(model="/data/shared/models/TinyLlama-1.1B-Chat-v1.0/")
    print(config)
    """
   (py312) wangpengcheng@g0004:~/vllm/nano-vllm$ python nanovllm/config.py
    Config(model='/data/shared/models/TinyLlama-1.1B-Chat-v1.0/', 
    max_num_batched_tokens=16384, max_num_seqs=512, max_model_len=2048, gpu_memory_utilization=0.9, 
    tensor_parallel_size=1, enforce_eager=False, 
    hf_config=LlamaConfig {
        "architectures": [
            "LlamaForCausalLM"
        ],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "dtype": "bfloat16",
        "eos_token_id": 2,
        "head_dim": 64,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "initializer_range": 0.02,
        "intermediate_size": 5632,
        "max_position_embeddings": 2048,
        "mlp_bias": false,
        "model_type": "llama",
        "num_attention_heads": 32,
        "num_hidden_layers": 22,
        "num_key_value_heads": 4,
        "pretraining_tp": 1,
        "rms_norm_eps": 1e-05,
        "rope_scaling": null,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "transformers_version": "4.57.2",
        "use_cache": true,
        "vocab_size": 32000
    }
    , 
    eos=-1, 
    kvcache_block_size=x, 
    num_kvcache_blocks=-1) 
    
    """
