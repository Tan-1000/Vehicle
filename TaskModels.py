import numpy as np


class MMB_TaskGenerator:
    """
    基于 MMB（Markov Modulated Bernoulli Process，马尔可夫调制伯努利过程）
    的车辆计算任务生成器。

    该模型适用于 SAGIN-MEC 中的快时间尺度任务到达建模：
    1. 每个离散时间步都先经历底层马尔可夫状态转移；
    2. 再由当前状态对应的伯努利到达概率决定是否有新任务到达；
    3. 若到达，则采样物理任务三元组 T = (D, C, tau)。

    这里特别强调 MMB 的数学结构：

        S[k] \in {0, 1}                              底层离散状态
        P(S[k+1] = j | S[k] = i) = P_ij             DTMC 状态转移
        A[k] | S[k] = s ~ Bernoulli(p_s)            条件伯努利到达

    因而单步任务到达过程不是独立同分布，而是受到慢变“驾驶/环境复杂度状态”
    的调制，天然能产生业务突发性（burstiness）。
    """

    def __init__(
        self,
        transition_matrix,
        arrival_probs,
        initial_state=0,
        size_distribution="uniform",
        size_min_bits=512 * 1024 * 8,
        size_max_bits=1024 * 1024 * 8,
        size_mean_bits=None,
        size_std_bits=None,
        cycles_per_bit_distribution="truncnorm",
        cycles_per_bit_min=300.0,
        cycles_per_bit_max=600.0,
        cycles_per_bit_mean=450.0,
        cycles_per_bit_std=300.0,
        deadline_distribution="constant",
        deadline_min_s=0.15,
        deadline_max_s=0.35,
        deadline_mean_s=0.2,
        deadline_std_s=0.03,
        rng_seed=None,
    ):
        self.transition_matrix = np.asarray(transition_matrix, dtype=float)
        self.arrival_probs = np.asarray(arrival_probs, dtype=float).reshape(-1)
        self.current_state = int(initial_state)
        self.size_distribution = str(size_distribution).lower()
        self.size_min_bits = float(size_min_bits)
        self.size_max_bits = float(size_max_bits)
        self.size_mean_bits = (
            0.5 * (self.size_min_bits + self.size_max_bits)
            if size_mean_bits is None
            else float(size_mean_bits)
        )
        self.size_std_bits = (
            (self.size_max_bits - self.size_min_bits) / 6.0
            if size_std_bits is None
            else float(size_std_bits)
        )
        self.cycles_per_bit_distribution = str(cycles_per_bit_distribution).lower()
        self.cycles_per_bit_min = float(cycles_per_bit_min)
        self.cycles_per_bit_max = float(cycles_per_bit_max)
        self.cycles_per_bit_mean = float(cycles_per_bit_mean)
        self.cycles_per_bit_std = float(cycles_per_bit_std)
        self.deadline_distribution = str(deadline_distribution).lower()
        self.deadline_min_s = float(deadline_min_s)
        self.deadline_max_s = float(deadline_max_s)
        self.deadline_mean_s = float(deadline_mean_s)
        self.deadline_std_s = float(deadline_std_s)
        self.rng = np.random.default_rng(rng_seed)

        self._validate_parameters()

        self.step_count = 0
        self.total_generated_tasks = 0
        self.pending_tasks = []
        self.total_pending_size_bits = 0.0
        self.total_pending_cycles = 0.0

    def _validate_parameters(self):
        if self.transition_matrix.ndim != 2:
            raise ValueError("transition_matrix must be a 2D square matrix.")
        if self.transition_matrix.shape[0] != self.transition_matrix.shape[1]:
            raise ValueError("transition_matrix must be square.")
        if self.transition_matrix.shape[0] != self.arrival_probs.size:
            raise ValueError(
                "The number of arrival probabilities must match the number of Markov states."
            )
        if np.any(self.transition_matrix < 0.0):
            raise ValueError("transition_matrix cannot contain negative probabilities.")
        if np.any(self.arrival_probs < 0.0) or np.any(self.arrival_probs > 1.0):
            raise ValueError("arrival_probs must lie in [0, 1].")
        if not (0 <= self.current_state < self.arrival_probs.size):
            raise ValueError("initial_state is out of range.")

        row_sums = self.transition_matrix.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-8):
            raise ValueError("Each row of transition_matrix must sum to 1.")

        if self.size_min_bits <= 0.0 or self.size_max_bits <= 0.0:
            raise ValueError("Task size bounds must be strictly positive.")
        if self.size_min_bits > self.size_max_bits:
            raise ValueError("size_min_bits cannot exceed size_max_bits.")
        if self.cycles_per_bit_min <= 0.0 or self.cycles_per_bit_max <= 0.0:
            raise ValueError("cycles_per_bit bounds must be strictly positive.")
        if self.cycles_per_bit_min > self.cycles_per_bit_max:
            raise ValueError("cycles_per_bit_min cannot exceed cycles_per_bit_max.")
        if self.deadline_min_s <= 0.0 or self.deadline_max_s <= 0.0:
            raise ValueError("Deadline bounds must be strictly positive.")
        if self.deadline_min_s > self.deadline_max_s:
            raise ValueError("deadline_min_s cannot exceed deadline_max_s.")
        if self.size_std_bits < 0.0 or self.cycles_per_bit_std < 0.0 or self.deadline_std_s < 0.0:
            raise ValueError("Standard deviations must be non-negative.")

        valid_distributions = {"uniform", "truncnorm", "constant"}
        if self.size_distribution not in {"uniform", "truncnorm"}:
            raise ValueError("size_distribution must be either 'uniform' or 'truncnorm'.")
        if self.cycles_per_bit_distribution not in {"uniform", "truncnorm"}:
            raise ValueError(
                "cycles_per_bit_distribution must be either 'uniform' or 'truncnorm'."
            )
        if self.deadline_distribution not in valid_distributions:
            raise ValueError(
                "deadline_distribution must be one of 'constant', 'uniform', or 'truncnorm'."
            )

    def _sample_next_state(self):
        """
        MMB 的第 1 步：底层 DTMC 状态游走。

        若当前状态为 i，则下一状态 S[k+1] 依据第 i 行转移概率采样：

            S[k+1] ~ Categorical(P_i0, P_i1, ..., P_iM)

        对于本题最典型的两状态情形：
            State 0: 平稳巡航，低任务到达率
            State 1: 复杂/紧急环境，高任务到达率
        """
        transition_probs = self.transition_matrix[self.current_state]
        self.current_state = int(self.rng.choice(self.arrival_probs.size, p=transition_probs))
        return self.current_state

    def _sample_bernoulli_arrival(self):
        """
        MMB 的第 2 步：条件伯努利投币。

        当底层状态为 s 时：

            A[k] | S[k] = s ~ Bernoulli(p_s)

        若 A[k] = 1，则本时间步有且仅有一个新任务到达；
        若 A[k] = 0，则本时间步没有新任务。
        """
        arrival_prob = float(self.arrival_probs[self.current_state])
        return bool(self.rng.random() < arrival_prob), arrival_prob

    def _sample_truncated_normal(self, mean, std, lower, upper):
        """
        仅用 Numpy 实现截断高斯采样。

        数学上目标分布为：
            X ~ N(mean, std^2), conditioned on lower <= X <= upper

        这里采用简单的拒绝采样：
        1. 若标准差为 0，则退化为常数后再裁剪；
        2. 否则循环采样直到落入合法区间。

        由于这里只在单个任务到达时采一个标量，计算代价很小，不会引入阻塞式等待。
        """
        if std <= 0.0:
            return float(np.clip(mean, lower, upper))

        while True:
            sample = self.rng.normal(loc=mean, scale=std)
            if lower <= sample <= upper:
                return float(sample)

    def _sample_task_size_bits(self):
        if self.size_distribution == "uniform":
            return float(self.rng.uniform(self.size_min_bits, self.size_max_bits))
        return self._sample_truncated_normal(
            mean=self.size_mean_bits,
            std=self.size_std_bits,
            lower=self.size_min_bits,
            upper=self.size_max_bits,
        )

    def _sample_cycles_per_bit(self):
        if self.cycles_per_bit_distribution == "uniform":
            return float(
                self.rng.uniform(self.cycles_per_bit_min, self.cycles_per_bit_max)
            )
        return self._sample_truncated_normal(
            mean=self.cycles_per_bit_mean,
            std=self.cycles_per_bit_std,
            lower=self.cycles_per_bit_min,
            upper=self.cycles_per_bit_max,
        )

    def _sample_deadline_s(self):
        if self.deadline_distribution == "constant":
            return float(np.clip(self.deadline_mean_s, self.deadline_min_s, self.deadline_max_s))
        if self.deadline_distribution == "uniform":
            return float(self.rng.uniform(self.deadline_min_s, self.deadline_max_s))
        return self._sample_truncated_normal(
            mean=self.deadline_mean_s,
            std=self.deadline_std_s,
            lower=self.deadline_min_s,
            upper=self.deadline_max_s,
        )

    def generate_task_step(self):
        """
        在一个快时间尺度离散步上推进一次 MMB 任务生成过程。

        执行顺序严格如下：
        1. 状态转移：依据 DTMC 更新 current_state；
        2. 伯努利到达：依据该状态的 arrival_prob 决定是否有新任务；
        3. 若有新任务，则采样物理任务三元组：
               D   : 数据量（bits）
               w   : 每比特所需计算密度（cycles/bit）
               C=D*w: 总 CPU 周期需求
               tau : 最大容忍时延（seconds）

        Returns
        -------
        dict or None
            无任务时返回 None。
            有任务时返回：
            {
                "task_id": int,
                "burst_state": int,
                "size_bits": D,
                "cycles_per_bit": w,
                "cycles": C,
                "deadline": tau
            }
        """
        self.step_count += 1
        burst_state = self._sample_next_state()
        has_arrival, arrival_prob = self._sample_bernoulli_arrival()

        if not has_arrival:
            return None

        size_bits = self._sample_task_size_bits()
        cycles_per_bit = self._sample_cycles_per_bit()
        cycles = float(size_bits * cycles_per_bit)
        deadline = self._sample_deadline_s()

        task = {
            "task_id": int(self.total_generated_tasks),
            "burst_state": int(burst_state),
            "arrival_probability": float(arrival_prob),
            "size_bits": float(size_bits),
            "cycles_per_bit": float(cycles_per_bit),
            "cycles": float(cycles),
            "deadline": float(deadline),
            "arrival_step": int(self.step_count),
        }

        self.pending_tasks.append(task.copy())
        self.total_generated_tasks += 1
        self.total_pending_size_bits += float(size_bits)
        self.total_pending_cycles += float(cycles)
        return task

    def get_current_burst_state(self):
        """
        为 MADRL 的车辆 Actor 预留的观测接口。

        可观测的突发状态至少应包含两类信息：
        1. 当前底层 MMB 隐状态 current_state；
        2. 当前累计排队任务压力（待传输数据量、待执行 CPU 周期数、待处理任务数）。

        Returns
        -------
        dict
            {
                "current_state": 0 or 1,
                "num_pending_tasks": ...,
                "total_pending_size_bits": ...,
                "total_pending_cycles": ...,
                "total_generated_tasks": ...,
                "step_count": ...
            }
        """
        return {
            "current_state": int(self.current_state),
            "num_pending_tasks": int(len(self.pending_tasks)),
            "total_pending_size_bits": float(self.total_pending_size_bits),
            "total_pending_cycles": float(self.total_pending_cycles),
            "total_generated_tasks": int(self.total_generated_tasks),
            "step_count": int(self.step_count),
        }

    def peek_pending_tasks(self):
        """
        返回当前待处理任务队列的浅拷贝，便于调度器读取而不破坏内部状态。
        """
        return [task.copy() for task in self.pending_tasks]

    def pop_next_task(self):
        """
        以 FIFO 方式弹出最早到达的任务，并同步更新累计排队统计量。
        若队列为空则返回 None。
        """
        if not self.pending_tasks:
            return None

        task = self.pending_tasks.pop(0)
        self.total_pending_size_bits -= float(task["size_bits"])
        self.total_pending_cycles -= float(task["cycles"])
        self.total_pending_size_bits = max(self.total_pending_size_bits, 0.0)
        self.total_pending_cycles = max(self.total_pending_cycles, 0.0)
        return task

    def clear_pending_tasks(self):
        """
        清空所有待处理任务队列。
        该函数适合在 episode reset 或环境重置时调用。
        """
        self.pending_tasks = []
        self.total_pending_size_bits = 0.0
        self.total_pending_cycles = 0.0

    def reset(self, initial_state=None):
        """
        重置 MMB 生成器内部状态，但不修改统计分布参数。
        """
        if initial_state is not None:
            initial_state = int(initial_state)
            if not (0 <= initial_state < self.arrival_probs.size):
                raise ValueError("initial_state is out of range.")
            self.current_state = initial_state

        self.step_count = 0
        self.total_generated_tasks = 0
        self.clear_pending_tasks()
