import collections
import math
import queue as Que
import time

import numpy as np
import torch
from joblib import Parallel, delayed


def pairwise_distance_function(data1, data2):
    bsz = len(data1)
    times = bsz // 4
    res = []
    for t in range(times):
        cur_data1 = data1[t * 4:(t + 1) * 4]
        res_tmp = ((cur_data1.unsqueeze(dim=1) - data2) ** 2.0).sum(-1)
        res.append(res_tmp)
    return torch.cat(res, dim=0)


def initialize(X, num_clusters):
    indices = torch.randperm(X.shape[0], device=X.device)
    return X[indices].view(num_clusters, -1, X.shape[-1]).mean(dim=1)


def kmeans_equal(
    X,
    num_clusters=2,
    cluster_size=10,
    max_iters=100,
    initial_state=None,
    update_centers=True,
    tol=1e-6,
):
    assert X.shape[0] == num_clusters * cluster_size
    if initial_state is None:
        initial_state = initialize(X, num_clusters)
    iteration = 0

    final_choice = torch.full((X.shape[0],), -1, dtype=torch.int64, device=X.device)
    left_index = torch.full((X.shape[0],), True, dtype=torch.bool, device=X.device)
    all_ins_ids = torch.arange(X.shape[0], device=X.device)
    while True:
        choices = torch.argsort(pairwise_distance_function(X, initial_state), dim=-1)
        initial_state_pre = initial_state.clone()
        left_index[:] = True
        for index in torch.randperm(num_clusters, device=X.device):
            cluster_positions = torch.argmax((choices[left_index] == index).to(torch.long), dim=-1)
            selected_ind = all_ins_ids[left_index].gather(
                dim=0,
                index=torch.argsort(cluster_positions, dim=-1)[:cluster_size],
            )
            final_choice.scatter_(0, selected_ind, value=index)
            left_index.scatter_(0, selected_ind, value=False)

            if update_centers:
                initial_state[index] = torch.gather(
                    X,
                    0,
                    index=selected_ind.view(-1, 1).expand(cluster_size, X.shape[1]),
                ).mean(dim=0)
        center_shift = torch.sqrt(torch.sum((initial_state - initial_state_pre) ** 2, dim=1)).sum()
        iteration += 1

        if center_shift ** 2 < tol or iteration >= max_iters:
            break

    return final_choice, initial_state


class ConstructKmeansTree:
    def __init__(self, parall):
        self.timeout = 5
        self.parall = parall

    def train(self, data=None, k=4, max_iters=100, feature_ratio=0.8):
        assert data is not None, "provide data please"
        self.k = k
        self.max_iters = max_iters
        self.feature_ratio = feature_ratio
        self.data = torch.as_tensor(data, dtype=torch.float32)
        self.ids = torch.arange(self.data.shape[0], dtype=torch.int64)

        queue = Que.Queue()
        mini_batch_queue = Que.Queue()
        while True:
            try:
                queue.put((0, self.ids), timeout=self.timeout)
                break
            except Exception:
                pass

        while queue.qsize() > 0:
            pcode, index = queue.get()
            if len(index) <= 1024:
                while True:
                    try:
                        mini_batch_queue.put((pcode, index), timeout=self.timeout)
                        break
                    except Exception:
                        pass
            else:
                tstart = time.time()
                result_matrix = self._kmeans(index)
                self.timeout = int(0.4 * self.timeout + 0.6 * (time.time() - tstart))
                if self.timeout < 5:
                    self.timeout = 5

                for c in range(self.k):
                    while True:
                        try:
                            queue.put((self.k * pcode + c + 1, result_matrix[c]), timeout=self.timeout)
                            break
                        except Exception:
                            pass

        qcodes, indice = [], []
        while mini_batch_queue.qsize() > 0:
            pcode, index = mini_batch_queue.get()
            qcodes.append(pcode)
            indice.append(index)
        make_job = delayed(self._minbatch)
        rets = Parallel(n_jobs=self.parall)(make_job(pcode, index) for pcode, index in zip(qcodes, indice))
        id_code_list = []
        for ret in rets:
            id_code_list.extend(ret)
        id_code_list.sort(key=lambda x: x[0])
        ids = torch.LongTensor([item_id for item_id, _ in id_code_list])
        codes = torch.LongTensor([code for _, code in id_code_list])
        return ids, codes

    def _minbatch(self, pcode, index):
        dq = collections.deque()
        dq.append((pcode, index))
        id_code_list = []
        while dq:
            pcode, index = dq.popleft()
            if len(index) == self.k:
                for i in range(self.k):
                    id_code_list.append((index[i].item(), self.k * pcode + 1 + i))
            elif len(index) > self.k:
                result_matrix = self._kmeans(index)
                if result_matrix.shape[1] >= self.k:
                    for c in range(self.k):
                        dq.append((self.k * pcode + c + 1, result_matrix[c]))
                else:
                    raise AssertionError("wrong size of index")
            else:
                raise AssertionError("wrong size of index")
        return id_code_list

    def _kmeans(self, index):
        assert len(index) % self.k == 0
        cluster_size = len(index) // self.k
        with torch.no_grad():
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            data = self.data.to(device)
            selected_feature = torch.randperm(data.shape[1], device=device)[:math.ceil(self.feature_ratio * data.shape[1])]
            choices, _ = kmeans_equal(
                data[:, selected_feature][index.to(device)],
                cluster_size=cluster_size,
                num_clusters=self.k,
                max_iters=self.max_iters,
            )
        result_index = torch.full((self.k, cluster_size), -1, dtype=torch.int64, device=choices.device)
        index = index.to(choices.device)
        for c in range(self.k):
            result_index[c] = index[choices == c]
        return result_index.cpu()
