from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


# 定义了sequence的三种状态
class SequenceStatus(Enum):
    WAITING = auto()  # auto是枚举类的自动赋值
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    # block_size 和 counter 是类变量，不是实例变量，类似 c++ 中的static变量

    block_size = 256  # Block的大小， 表示x个token会存储到同一个Block中
    counter = count()  # counter是序列ID的计数器

    def __init__(
        self,
        token_ids: list[int],  # 输入的 prompt 的 token IDs
        sampling_params=SamplingParams(),
    ):
        self.seq_id = next(
            Sequence.counter
        )  # 每个sequence的唯一ID，是全局的第几个sequence

        self.status = SequenceStatus.WAITING

        # ------------------------------------------------ #
        #             token相关的信息
        # ------------------------------------------------ #
        self.num_prompt_tokens = len(token_ids)  # 输入的prompt 的 token数量，不会变化
        self.token_ids = copy(
            token_ids
        )  # 后续在gerate中，会更新该变量。 最终的token_ids是输入的prompt和generate出来的token的合集
        self.num_tokens = len(self.token_ids)
        self.last_token = token_ids[-1]

        # ------------------------------------------------ #
        #             KV cache相关的信息
        # ------------------------------------------------ #
        self.num_cached_tokens = 0
        self.block_table = []

        # ------------------------------------------------ #
        #             sampling相关的信息
        # ------------------------------------------------ #
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        # 返回当前sequence的token的长度
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        # generate出来的token数量
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        # 输入的prompt的token IDs
        return self.token_ids[: self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        # generate出来的token IDs
        return self.token_ids[self.num_prompt_tokens :]

    @property
    def num_cached_blocks(self):
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self):
        """
        这个序列已经占了多少个block
        """
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        """
        返回第i个block中的token IDs
        """
        assert 0 <= i < self.num_blocks
        return self.token_ids[i * self.block_size : (i + 1) * self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        return (
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.block_table,
            self.token_ids if self.num_completion_tokens == 0 else self.last_token,
        )

    def __setstate__(self, state):
        (
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.block_table,
        ) = state[:-1]
        if self.num_completion_tokens == 0:
            self.token_ids = state[-1]
        else:
            self.last_token = state[-1]
