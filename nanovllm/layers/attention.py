import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1:
        return

    # ------------------------------------------------ #
    #             计算key和value的偏移量
    # ------------------------------------------------ #
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)

    # ------------------------------------------------ #
    #             获得这个线程的 key和value
    # ------------------------------------------------ #
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)

    # ------------------------------------------------ #
    #             获得cache_offsets
    # ------------------------------------------------ #
    cache_offsets = slot * D + tl.arange(0, D)

    # ------------------------------------------------ #
    #             存储key和value
    # ------------------------------------------------ #
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N

    # ------------------------------------------------ #
    #             存储kvcache，调用的是triton的kernel函数
    # ------------------------------------------------ #
    store_kvcache_kernel[(N,)](
        key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D
    )


def store_kvcache_simple(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    """
    参数：
    key: (N,num_heads,head_dim)
    value: (N,num_heads,head_dim)
    k_cache: (max_blocks, num_heads,head_dim)
    v_cache: (max_blocks, num_heads,head_dim)
    slot_mapping: 指示每一个token应该存储在缓存中的哪个位置, 形状为[N]
    """
    N, num_heads, head_dim = key.shape

    # 根据 slot_mapping 索引，将 key 和 value 存储到 k_cache 和 v_cache 中
    for i in range(N):
        slot = slot_mapping[i].item()
        k_cache[slot // 256, slot % 256] = key[i]
        v_cache[slot // 256, slot % 256] = value[i]


class Attention(nn.Module):
    forward_count: int = 0  # 记录forward的次数

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
        i_layer: int = -1,
    ):
        super().__init__()
        self.i_layer = i_layer
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        if self.i_layer == 0:
            Attention.forward_count += 1

        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache

        # ------------------------------------------------ #
        #             在预热阶段，k_cache 和 v_cache都是空
        # ------------------------------------------------ #
        if k_cache.numel() and v_cache.numel():
            # store_kvcache(k, v, k_cache, v_cache,  context.slot_mapping)
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        if context.is_prefill:
            if context.block_tables is not None:  # prefix cache
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(
                q,
                k,
                v,
                max_seqlen_q=context.max_seqlen_q,
                cu_seqlens_q=context.cu_seqlens_q,
                max_seqlen_k=context.max_seqlen_k,
                cu_seqlens_k=context.cu_seqlens_k,
                softmax_scale=self.scale,
                causal=True,
                block_table=context.block_tables,
            )
        else:  # decode
            o = flash_attn_with_kvcache(
                q.unsqueeze(1),
                k_cache,
                v_cache,
                cache_seqlens=context.context_lens,
                block_table=context.block_tables,
                softmax_scale=self.scale,
                causal=True,
            )

            if self.i_layer == 0:
                print(f" !!!forward_count: {Attention.forward_count}")
                print(f"o.shape: {o.shape}")

        return o
