import math
import numpy as np
import torch

from allrec.models.EAGER.KmeansTree import ConstructKmeansTree


class Tree:
    def __init__(self, data=None, max_iters=100, feature_ratio=0.8, item_num=1000, k=2, init_way='random', construct=True, parall=4, tree_height=None):
        self.item_num = item_num
        self.k = k
        if construct:
            self.init_tree(data=data, max_iters=max_iters, init_way=init_way, feature_ratio=feature_ratio, parall=parall, tree_height=tree_height)

    def init_tree(self, data=None, max_iters=100, init_way='random', feature_ratio=0.8, parall=4, tree_height=None):
        self.tree_height = tree_height if tree_height is not None else math.ceil(math.log(self.item_num, self.k))
        num_all_leaf_code = self.k ** self.tree_height
        self.code_to_item = torch.zeros((num_all_leaf_code,), dtype=torch.int64)
        self.item_to_code = {item_id: [] for item_id in range(self.item_num)}
        if init_way.lower() in {'datakm', 'embkm'}:
            assert data is not None
            assert data.shape[0] == self.item_num
            if data.shape[0] > num_all_leaf_code:
                raise ValueError(
                    f"EAGER official-tree mode requires item_num <= codebook_size^n_codebook, "
                    f"but got item_num={data.shape[0]}, leaf_capacity={num_all_leaf_code}. "
                    f"Increase n_codebook/codebook_size or switch to another tokenizer/model."
                )
            constructer = ConstructKmeansTree(parall=parall)
            if data.shape[0] <= num_all_leaf_code:
                if data.shape[0] == num_all_leaf_code:
                    index = torch.arange(self.item_num)
                else:
                    index = torch.cat(
                        [
                            torch.arange(self.item_num),
                            torch.randint(low=0, high=self.item_num, size=(num_all_leaf_code - self.item_num,)),
                        ],
                        dim=0,
                    )
                    index[:] = index[torch.randperm(index.nelement())]
                item_ids, leaf_node_codes = constructer.train(
                    data=np.asarray(data, dtype=np.float32)[index.numpy()],
                    k=self.k,
                    max_iters=max_iters,
                    feature_ratio=feature_ratio,
                )
                start_code = int((self.k ** self.tree_height - 1) / (self.k - 1))
                end_code = int((self.k ** (self.tree_height + 1) - 1) / (self.k - 1) - 1)
                assert leaf_node_codes.min().item() == start_code
                assert leaf_node_codes.max().item() == end_code
                for i, j, code in zip(range(len(index)), item_ids, leaf_node_codes):
                    assert i == j.item()
                    real_item_id = index[i].item()
                    reverse_path, tc = [], code.item()
                    for _ in range(self.tree_height):
                        reverse_path.append((tc - 1) % self.k)
                        tc = (tc - 1) // self.k
                    self.item_to_code[real_item_id].append(torch.LongTensor(reverse_path[::-1]))
                    self.code_to_item[code.item() - start_code] = real_item_id
            item_to_code_mat = torch.full((self.item_num, self.tree_height), -1, dtype=torch.int64)
            for item_id, paths in self.item_to_code.items():
                if len(paths) == 0:
                    continue
                item_to_code_mat[item_id] = paths[0]
            self.item_to_code = item_to_code_mat
            self.card = torch.zeros(self.tree_height)
            for i in range(self.tree_height):
                self.card[i] = self.k ** (self.tree_height - i - 1)
        else:
            raise ValueError(f"Unsupported init_way for EAGER alignment: {init_way}")

    def path_to_label(self, batch_pred_seq: torch.Tensor) -> torch.Tensor:
        batch_code_value = ((batch_pred_seq * self.card.to(batch_pred_seq.device)).sum(-1)).long()
        batch_code_value = torch.clamp(batch_code_value, min=0, max=self.code_to_item.numel() - 1)
        return self.code_to_item.to(batch_pred_seq.device)[batch_code_value]
