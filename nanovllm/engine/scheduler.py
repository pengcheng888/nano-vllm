from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:
    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs  # 相当于bs

        self.max_num_batched_tokens = (
            config.max_num_batched_tokens
        )  # 所有bs中的token加起来有多少个

        self.eos = config.eos

        # ------------------------------------------------ #
        #             创建block_manager
        # ------------------------------------------------ #
        self.block_manager = BlockManager(
            config.num_kvcache_blocks, config.kvcache_block_size
        )

        # ------------------------------------------------ #
        #             创建waiting和running队列
        # ------------------------------------------------ #
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        # ------------------------------------------------ #
        #             优先处理 prefill的sequence
        # ------------------------------------------------ #
        scheduled_seqs = []  # 存储本次schedule中分配到的sequence
        num_seqs = 0  # 已经分配到的sequence数量
        num_batched_tokens = 0  # 已经分配到的token数量
        while self.waiting and num_seqs < self.max_num_seqs:
            # ------------------------------------------------ #
            #             从waiting队列中取出第一个 sequence
            # ------------------------------------------------ #
            seq = self.waiting[0]
            if num_batched_tokens + len(
                seq
            ) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
                break

            # ------------------------------------------------ #
            #             分配block
            # ------------------------------------------------ #
            num_seqs += 1
            self.block_manager.allocate(seq)
            num_batched_tokens += len(seq) - seq.num_cached_tokens
            seq.status = SequenceStatus.RUNNING

            # ------------------------------------------------ #
            #             将sequence从waiting队列中移到running队列中
            # ------------------------------------------------ #
            self.waiting.popleft()
            self.running.append(seq)

            # ------------------------------------------------ #
            #             将sequence添加到当前的scheduled_seqs中
            # ------------------------------------------------ #
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # ------------------------------------------------ #
        #             其次处理 decode的sequence
        # ------------------------------------------------ #
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()

            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                num_seqs += 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)

        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))

        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        """
        抢占/中断一个正在运行的序列，将其状态从RUNNING改为WAITING，并释放其占用的KV Cache资源。
        具体来说：
        状态变更：将序列的状态从SequenceStatus.RUNNING改为SequenceStatus.WAITING
        资源释放：通过block_manager.deallocate(seq)释放该序列占用的KV Cache块
        队列转移：将该序列从running队列移到waiting队列的头部（使用appendleft）
        """
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        """
        更新sequence的中的变量；
        判断是否结束；
        """
        for seq, token_id in zip(seqs, token_ids):
            seq.append_token(token_id)
            if (
                not seq.ignore_eos and token_id == self.eos
            ) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
