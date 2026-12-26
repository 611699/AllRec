import csv
import json
import os
import zipfile
import shutil
import subprocess
from collections import defaultdict
from itertools import chain
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from allrec.dataset import AbstractDataset
from allrec.utils import download_file


class MicroLens(AbstractDataset):
    """
    MicroLens 数据集封装(支持 50k / 100k,支持 csv / tsv 两种交互文件).

    配置示例:
    config = {
        "cache_dir": "...",
        "category": "50k",        # 或 "100k" / "MicroLens-50k" / "MicroLens-100k"
        "pair": "csv",            # 必须是 "csv" 或 "tsv"
        "min_user_interactions": 5
    }

    设计说明:
    1. 原始下载文件统一存放到:
       {cache_dir}/MicroLens/MicroLens-{scale}/raw/

    2. 按交互格式和用户最低交互次数隔离处理结果:
       {cache_dir}/MicroLens/MicroLens-{scale}/pair_{pair}_min{min_user_interactions}/processed/

    3. 与下游 tokenizer / pipeline 对齐,图像解压到:
       {cache_dir}/MicroLens/MicroLens-{scale}/pair_{pair}_min{min_user_interactions}/raw/images/{remapItemIntId}.jpg
    """
    def __init__(self, config: dict):
        super(MicroLens, self).__init__(config)

        self.dataset_specs = {
            "50k": {
                "dataset_name": "MicroLens-50k",
                "pairs_csv_name": "MicroLens-50k_pairs.csv",
                "pairs_csv_url": "https://recsys.westlake.edu.cn/MicroLens-50k-Dataset/MicroLens-50k_pairs.csv",
                "pairs_tsv_name": "MicroLens-50k_pairs.tsv",
                "pairs_tsv_url": "https://recsys.westlake.edu.cn/MicroLens-50k-Dataset/MicroLens-50k_pairs.tsv",
                "titles_name": "MicroLens-50k_titles.csv",
                "titles_url": "https://recsys.westlake.edu.cn/MicroLens-50k-Dataset/MicroLens-50k_titles.csv",
                "covers_mode": "single_zip",
                "covers_name": "MicroLens-50k_covers.zip",
                "covers_url": "https://recsys.westlake.edu.cn/MicroLens-50k-Dataset/MicroLens-50k_covers.zip",
            },
            "100k": {
                "dataset_name": "MicroLens-100k",
                "pairs_csv_name": "MicroLens-100k_pairs.csv",
                "pairs_csv_url": "https://recsys.westlake.edu.cn/MicroLens-100k-Dataset/MicroLens-100k_pairs.csv",
                "pairs_tsv_name": "MicroLens-100k_pairs.tsv",
                "pairs_tsv_url": "https://recsys.westlake.edu.cn/MicroLens-100k-Dataset/MicroLens-100k_pairs.tsv",
                "titles_name": "MicroLens-100k_title_en.csv",
                "titles_url": "https://recsys.westlake.edu.cn/MicroLens-100k-Dataset/MicroLens-100k_title_en.csv",
                "covers_mode": "single_zip",
                "covers_name": "MicroLens-100k_covers.zip",
                "covers_url": "https://recsys.westlake.edu.cn/MicroLens-100k-Dataset/MicroLens-100k_covers.zip",
            },
            "1m": {
                "dataset_name": "MicroLens-1M",
                "pairs_csv_name": "MicroLens-1M_pairs.csv",
                "pairs_csv_url": "https://recsys.westlake.edu.cn/MicroLens-1M-Dataset/MicroLens-1M_pairs.csv",
                "pairs_tsv_name": "MicroLens-1M_pairs.tsv",
                "pairs_tsv_url": "https://recsys.westlake.edu.cn/MicroLens-1M-Dataset/MicroLens-1M_pairs.tsv",
                "titles_name": "MicroLens-1M_title.csv",
                "titles_url": "https://recsys.westlake.edu.cn/MicroLens-1M-Dataset/MicroLens-1M_title.csv",
                "items_name": "MicroLens-1M_items.tsv",
                "items_url": "https://recsys.westlake.edu.cn/MicroLens-1M-Dataset/MicroLens-1M_items.tsv",
                "covers_mode": "split_zip",
                "covers_main_name": "1M_COVERS.zip",
                "covers_parts": [
                    ("1M_COVERS.z01", "https://recsys.westlake.edu.cn/MicroLens-1M-Dataset/1M_COVERS.z01"),
                    ("1M_COVERS.z02", "https://recsys.westlake.edu.cn/MicroLens-1M-Dataset/1M_COVERS.z02"),
                ],
                "covers_main_url": "https://recsys.westlake.edu.cn/MicroLens-1M-Dataset/1M_COVERS.zip",
            },
        }

        # -----------------------------
        # 读取配置
        # -----------------------------
        raw_category = config['category'] # MicroLens-100k or MicroLens-50k or MicroLens-1M
        self.scale = self._normalize_scale(raw_category) # 50k or 100k or 1M
        self.pair_format = config["pair"] # csv or tsv
        self.min_user_interactions = config["min_user_interactions"] # 5

        if self.pair_format not in {"csv", "tsv"}:
            raise ValueError(
                f'Invalid config["pair"]: {self.pair_format}. Expected "csv" or "tsv".'
            )

        self.dataset_name = self.dataset_specs[self.scale]["dataset_name"] # MicroLens-50k or MicroLens-100k or MicroLens-1M

        self._set_cache_dirs(
            "MicroLens", self.dataset_name, f"pair_{self.pair_format}_min{self.min_user_interactions}"
        )

        os.makedirs(self.source_raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        # 部分模型未声明 modality，但会直接读取元数据或编码图片。
        modality = config.get("modality")
        # MMPGR 的 modality 只控制语义 ID，计算相似度始终需要文本和图片。
        if config.get("model") == "MMPGR":
            modality = "multimodal"
        elif modality is None:
            model = config.get("model")
            if model in ("CARD", "DMMD4SR", "HM4SR", "MACRec", "MGSR", "MMGRec",
                         "MMSR", "MQL4GRec", "SGP4SR"):
                modality = "multimodal"
            elif model in ("ActionPiece", "CoCoRec", "DIGER", "LCRec", "RecGPT",
                           "RecJPQ", "S3Rec", "SETRec"):
                modality = "text"
        # GenRecEdit 冷启动编辑需要文本特征，与语义 ID 的来源无关。
        self.need_titles = modality in ("text", "collaborative_text", "multimodal") or (
            config.get("model") == "GenRecEdit" and config.get("apply_edit", False)
        )
        self.need_covers = modality in ("image", "multimodal")
        if self.need_covers:
            os.makedirs(self.images_dir, exist_ok=True)

        self.log(
            f"[DATASET] {self.dataset_name} | pair={self.pair_format} | "
            f"min_user_interactions={self.min_user_interactions}"
        )

        self._download_and_process_raw()

    # =========================================================
    # 基础工具
    # =========================================================

    def _normalize_scale(self, raw_category) -> str:
        """
        允许以下写法:
        - 50k
        - 100k
        - 1m
        - MicroLens-50k
        - MicroLens-100k
        - MicroLens-1M
        """
        category = str(raw_category).strip().lower()
        category = category.replace("microlens-", "").replace("microlens_", "")
        if category not in self.dataset_specs:
            raise ValueError(
                f'Invalid category: {raw_category}. Available: {list(self.dataset_specs.keys())}'
            )
        return category

    def _json_dump(self, obj: dict, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=4, ensure_ascii=False)

    def _json_load(self, path: str) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _sanitize_text(self, text) -> str:
        if text is None:
            return ""
        text = str(text)
        text = text.replace("\r", " ").replace("\n", " ").strip()
        text = " ".join(text.split())
        return text

    def _is_valid_local_file(self, path: str, file_kind: str) -> bool:
        """
        简单校验本地文件是否可用:
        - 文件存在
        - 大小 > 0
        - zip 文件额外检查是否是有效 zip
        """
        if not os.path.exists(path):
            return False
        if os.path.getsize(path) <= 0:
            return False
        if file_kind == "zip" and not zipfile.is_zipfile(path):
            return False
        return True

    def _ensure_local_file(self, local_path: str, url: str, file_kind: str = "text") -> str:
        """
        自动检测并下载文件:
        - 不存在 -> 下载
        - 大小为 0 / zip 损坏 -> 删除后重下
        """
        if self._is_valid_local_file(local_path, file_kind):
            self.log(f"[DATASET] Reuse existing file: {local_path}")
            return local_path

        if os.path.exists(local_path):
            self.log(f"[DATASET] Found invalid file, remove and re-download: {local_path}")
            try:
                os.remove(local_path)
            except Exception:
                pass

        self.log(f"[DATASET] Downloading: {url}")
        download_file(url, local_path)

        if not self._is_valid_local_file(local_path, file_kind):
            raise RuntimeError(f"Downloaded file is still invalid: {local_path}")

        return local_path

    def _resolve_source_files(self) -> Dict[str, object]:
        spec = self.dataset_specs[self.scale]

        local_files = {}

        # 当前 pair 对应的交互文件
        if self.pair_format == "csv":
            local_files["pairs"] = self._ensure_local_file(
                os.path.join(self.source_raw_dir, spec["pairs_csv_name"]),
                spec["pairs_csv_url"],
                file_kind="text",
            )
        else:
            local_files["pairs"] = self._ensure_local_file(
                os.path.join(self.source_raw_dir, spec["pairs_tsv_name"]),
                spec["pairs_tsv_url"],
                file_kind="text",
            )

        if self.need_titles:
            local_files["titles"] = self._ensure_local_file(
                os.path.join(self.source_raw_dir, spec["titles_name"]),
                spec["titles_url"],
                file_kind="text",
            )

        if not self.need_covers:
            return local_files

        # covers
        if spec["covers_mode"] == "single_zip":
            local_files["covers"] = {
                "mode": "single_zip",
                "main_zip": self._ensure_local_file(
                    os.path.join(self.source_raw_dir, spec["covers_name"]),
                    spec["covers_url"],
                    file_kind="zip",
                )
            }
        elif spec["covers_mode"] == "split_zip":
            main_zip = self._ensure_local_file(
                os.path.join(self.source_raw_dir, spec["covers_main_name"]),
                spec["covers_main_url"],
                file_kind="text",   # 注意:这里只能先按存在性校验,不能用 zipfile 判
            )

            part_paths = []
            for part_name, part_url in spec["covers_parts"]:
                part_path = self._ensure_local_file(
                    os.path.join(self.source_raw_dir, part_name),
                    part_url,
                    file_kind="text",
                )
                part_paths.append(part_path)

            local_files["covers"] = {
                "mode": "split_zip",
                "main_zip": main_zip,
                "parts": part_paths,
            }
        else:
            raise ValueError(f"Unknown covers_mode: {spec['covers_mode']}")

        return local_files


    def _extract_split_covers_with_system_tool(self, main_zip: str, images_dir: str) -> str:
        # 定义一个"临时解压目录"
        # 它放在 images_dir 的上一级目录里,名字固定叫 _tmp_cover_extract
        tmp_dir = os.path.join(os.path.dirname(images_dir), "_tmp_cover_extract")

        # 如果这个临时目录之前已经存在,先删掉
        # 这样可以避免上一次解压残留的旧文件影响这一次
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)

        # 重新创建一个干净的临时目录
        os.makedirs(tmp_dir, exist_ok=True)

        # 优先检查系统里有没有 7z
        # 如果有,就用 7z 来解压分卷 zip
        if shutil.which("7z") is not None:
            # 7z x     : 解压命令
            # main_zip : 入口 zip 文件(例如 1M_COVERS.zip)
            # -o...    : 指定输出目录
            # -y       : 遇到询问时默认 yes
            cmd = ["7z", "x", main_zip, f"-o{tmp_dir}", "-y"]

        # 如果没有 7z,再检查有没有 unzip
        elif shutil.which("unzip") is not None:
            # unzip -o : 覆盖已有文件
            # -d       : 指定输出目录
            cmd = ["unzip", "-o", main_zip, "-d", tmp_dir]

        # 如果 7z 和 unzip 都没有,就直接报错
        else:
            raise RuntimeError(
                "1M covers are split ZIP archives. Python zipfile cannot handle multipart ZIP. "
                "Please install 7z or unzip."
            )

        # 真正执行上面准备好的系统解压命令
        # check=True 表示:如果命令执行失败,直接抛异常
        subprocess.run(cmd, check=True)

        # 返回临时解压目录路径
        # 后面会用这个目录去遍历图片,再拷贝/重命名到真正的 images_dir
        return tmp_dir


    def _count_existing_images(self, images_dir: str) -> int:
        if not os.path.exists(images_dir):
            return 0
        return sum(
            1
            for name in os.listdir(images_dir)
            if name.lower().endswith(".jpg")
        )


    # =========================================================
    # 主流程
    # =========================================================
    def _download_and_process_raw(self) -> None:
        """
        主流程:
        1. 自动检查/下载当前 scale 的原始文件
        2. 根据 config["pair"] 选择 csv 或 tsv 构造训练序列
        3. remap id
        4. 按需解压封面图到 raw/images/{remapItemIntId}.jpg
        5. 按需构造 metadata
        """
        with self.accelerator.main_process_first():
            local_files = self._resolve_source_files()

        pair_input_path = local_files["pairs"]

        # 1) 构造训练序列与 ID 映射
        self.all_item_seqs, self.id_mapping = self._process_interactions(
            input_path=pair_input_path,
            output_path=self.processed_dir,
            pair_format=self.pair_format,
        )

        self.item2meta, self.item2imgUrl, self.item2allmeta = {}, {}, {}
        if self.need_titles:
            self.item2meta, self.item2imgUrl, self.item2allmeta = self._process_titles_csv(
                input_path=local_files["titles"],
                output_path=self.processed_dir,
            )

        if not self.need_covers:
            return

        covers_info = local_files["covers"]
        if covers_info["mode"] == "single_zip":
            self._extract_covers_zip(
                zip_path=covers_info["main_zip"],
                images_dir=self.images_dir,
                raw_item2int=self.id_mapping["item2id"],
            )
        # Pipeline 已按主进程优先加载数据集，其他进程直接复用共享目录中的封面。
        elif self.accelerator.is_main_process:
            extracted_dir = self._extract_split_covers_with_system_tool(
                main_zip=covers_info["main_zip"],
                images_dir=self.images_dir,
            )

            try:
                self._remap_extracted_cover_dir(
                    extracted_dir=extracted_dir,
                    images_dir=self.images_dir,
                    raw_item2int=self.id_mapping["item2id"],
                )
            finally:
                shutil.rmtree(extracted_dir, ignore_errors=True)

    def _remap_extracted_cover_dir(self, extracted_dir: str, images_dir: str, raw_item2int: dict) -> None:
        # 统计最终成功写入了多少张图片
        n_written = 0

        # 递归遍历 extracted_dir 目录下的所有文件
        # root: 当前目录路径
        # _: 子目录名(这里不用,所以写成 _)
        # files: 当前目录下的文件名列表
        for root, _, files in os.walk(extracted_dir):
            for fname in files:
                # 把文件名拆成"主文件名 + 后缀"
                # 例如 "12345.jpg" -> stem="12345", ext=".jpg"
                stem, ext = os.path.splitext(fname)

                # 只处理 jpg 图片,其它文件直接跳过
                if ext.lower() != ".jpg":
                    continue

                # 去掉文件名两边空格,得到原始 item id
                # 例如 "12345.jpg" -> raw_item = "12345"
                raw_item = stem.strip()

                # 如果这个原始 item 不在训练数据的 item 映射表里,跳过
                # 说明这张图不属于当前实际用到的 item 集合
                if raw_item not in raw_item2int:
                    continue

                # 根据原始 item id,找到 remap 之后的整数 item id
                item_int = raw_item2int[raw_item]

                # 源图片路径:临时解压目录里的原始图片
                src_path = os.path.join(root, fname)

                # 目标图片路径:真正给下游使用的路径
                # 文件名改成 remap 后的 item id,例如 42.jpg
                dst_path = os.path.join(images_dir, f"{item_int}.jpg")

                # 如果目标图片已经存在,就不重复写入,直接跳过
                if os.path.exists(dst_path):
                    continue

                # 以二进制方式读取源图片,并写入到目标路径
                with open(src_path, "rb") as src, open(dst_path, "wb") as dst:
                    dst.write(src.read())

                # 成功写入计数 +1
                n_written += 1

        # 打日志,输出这次一共成功重命名/拷贝了多少张图片
        self.log(f"[DATASET] 1M split covers remapped: wrote={n_written}")

    # =========================================================
    # interactions: csv / tsv -> all_item_seqs + id_mapping
    # =========================================================

    def _process_interactions(
        self,
        input_path: str,
        output_path: str,
        pair_format: str,
    ) -> Tuple[dict, dict]:
        """
        根据 pair_format = csv / tsv,选择不同解析逻辑.
        """
        seq_file = os.path.join(output_path, "all_item_seqs.json")
        id_mapping_file = os.path.join(output_path, "id_mapping.json")


        if (
            os.path.exists(seq_file)
            and os.path.exists(id_mapping_file)
        ):
            self.log("[DATASET] Loaded cached interaction sequences & id_mapping.")
            all_item_seqs = self._json_load(seq_file)
            id_mapping = self._json_load(id_mapping_file)
            return all_item_seqs, id_mapping

        if pair_format == "csv":
            item_seqs = self._build_item_seqs_from_csv(
                path=input_path, 
                min_user_interactions=self.min_user_interactions,
            )
        elif pair_format == "tsv":
            item_seqs = self._build_item_seqs_from_tsv(
                path=input_path,
                min_user_interactions=self.min_user_interactions,
            )
        else:
            raise ValueError(f"Unsupported pair_format: {pair_format}")

        all_item_seqs, id_mapping = self._remap_ids(item_seqs)

        self._json_dump(all_item_seqs, seq_file)
        self._json_dump(id_mapping, id_mapping_file)

        self.log(f"[DATASET] Saved processed sequences to {seq_file}")
        self.log(f"[DATASET] Saved id_mapping to {id_mapping_file}")

        return all_item_seqs, id_mapping

    def _looks_like_interaction_header(self, row: List[str]) -> bool:
        header_tokens = {str(x).strip().lower() for x in row}
        known = {
            "user",
            "item",
            "timestamp",
        }
        return len(header_tokens & known) > 0

    def _looks_like_title_header(self, row: List[str]) -> bool:
        header_tokens = {str(x).strip().lower() for x in row}
        known = {
            "item",
            "title",
        }
        return len(header_tokens & known) > 0

    def _find_column_index(
        self,
        header: List[str],                 # 表头这一行,例如 ["user", "item", "timestamp"]
        candidates: List[str],             # 可能的列名候选,例如 ["user", "user_id", "userid"]
        default: Optional[int] = None,     # 如果没找到,是否返回默认列下标
    ) -> int:
        # 先把表头统一处理成:去空格 + 小写
        header_norm = [str(x).strip().lower() for x in header]

        # 依次检查候选列名是否出现在表头里
        for cand in candidates:
            cand = cand.lower()
            if cand in header_norm:
                # 找到了就返回这一列在表头中的位置下标
                return header_norm.index(cand)

        # 如果没找到,但传了默认下标,就返回默认值
        if default is not None:
            return default

        # 如果没找到,而且也没有默认值,就直接报错
        raise ValueError(
            f"Cannot find column from candidates={candidates} in header={header}"
        )

    def _safe_parse_timestamp(self, raw) -> Optional[int]:
        try:
            return int(float(str(raw).strip()))
        except Exception:
            return None

    def _build_item_seqs_from_csv(
        self,
        path: str,
        min_user_interactions: int,
    ) -> Dict[str, List[str]]:
        """
        CSV 格式示例:
        user,item,timestamp
        36121,9580,1583378629552
        26572,9580,1583436719018
        ...

        逻辑:
        1. 读取 (user, item, timestamp)
        2. 按 user 聚合
        3. 对每个 user 按 timestamp 升序排序
        4. 得到 item sequence
        5. 过滤长度 < min_user_interactions 的用户
        """
        self.log(
            f"[DATASET] Processing pairs.csv "
            f"(min_user_interactions={min_user_interactions}) ..."
        )

        user_events: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
        n_rows = 0
        n_valid = 0

        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            first_row = next(reader, None)

            if first_row is None:
                raise ValueError(f"Empty csv file: {path}")
            # 有表头
            if self._looks_like_interaction_header(first_row):
                header = [str(x).strip() for x in first_row]
                user_idx = self._find_column_index(
                    header, ["user", "user_id", "userid", "uid"], default=0
                )
                item_idx = self._find_column_index(
                    header, ["item", "item_id", "itemid", "iid"], default=1
                )
                time_idx = self._find_column_index(
                    header, ["timestamp", "time", "ts", "unixreviewtime"], default=2
                )
                row_iter = reader
            else: # 没有表头
                user_idx, item_idx, time_idx = 0, 1, 2
                row_iter = chain([first_row], reader)

            required_max_idx = max(user_idx, item_idx, time_idx)

            for row in tqdm(row_iter, desc="Reading pairs.csv"):
                if not row or len(row) <= required_max_idx:
                    continue

                n_rows += 1
                user_raw = str(row[user_idx]).strip()
                item_raw = str(row[item_idx]).strip()
                timestamp = self._safe_parse_timestamp(row[time_idx])

                if not user_raw or not item_raw or timestamp is None:
                    continue

                user_events[user_raw].append((timestamp, item_raw))
                n_valid += 1

        self.log(f"[DATASET] pairs.csv valid interactions: {n_valid}/{n_rows}")

        item_seqs: Dict[str, List[str]] = {}
        kept_users = 0

        for user_raw, events in tqdm(
            user_events.items(),
            desc="Sorting csv interactions",
            total=len(user_events),
        ):
            events.sort(key=lambda x: x[0])  # 按 timestamp 升序
            items = [item for _, item in events]

            if len(items) < min_user_interactions:
                continue

            item_seqs[user_raw] = items
            kept_users += 1

        self.log(
            f"[DATASET] pairs.csv users kept: {kept_users}/{len(user_events)}"
        )
        return item_seqs

    def _build_item_seqs_from_tsv(
        self,
        path: str,
        min_user_interactions: int,
    ) -> Dict[str, List[str]]:
        """
        TSV 格式示例:
        1\t1958 6346 15223 17700 1707
        2\t16657 915 9127 3775 9500 10949 5299
        ...

        逻辑:
        - 每一行已经是一个用户的顺序序列
        - 直接读取并过滤长度 < min_user_interactions 的用户
        """
        self.log(
            f"[DATASET] Processing pairs.tsv "
            f"(min_user_interactions={min_user_interactions}) ..."
        )

        user2seq: Dict[str, List[str]] = defaultdict(list)
        n_lines = 0

        with open(path, "r", encoding="utf-8-sig") as f:
            for line in tqdm(f, desc="Reading pairs.tsv"):
                line = line.strip()
                if not line:
                    continue

                n_lines += 1

                if "\t" not in line:
                    continue

                user_raw, items_raw = line.split("\t", 1)
                user_raw = str(user_raw).strip()
                items = [str(x).strip() for x in items_raw.strip().split() if str(x).strip()]

                if not user_raw or len(items) == 0:
                    continue

                if user_raw in user2seq:
                    raise ValueError(f"Duplicate user found in tsv: {user_raw}")

                user2seq[user_raw] = items

        filtered_item_seqs: Dict[str, List[str]] = {}
        for user_raw, items in user2seq.items():
            if len(items) >= min_user_interactions:
                filtered_item_seqs[user_raw] = items

        self.log(
            f"[DATASET] pairs.tsv users kept: {len(filtered_item_seqs)}/{len(user2seq)} "
            f"(lines={n_lines})"
        )

        return filtered_item_seqs

    def _remap_ids(self, item_seqs: Dict[str, List[str]]) -> Tuple[dict, dict]:
        """
        与 AmazonReviews2018 保持一致:
        - all_item_seqs 里的 item 仍然保存 raw item id(字符串)
        - id_mapping 额外维护 raw -> int 的映射
        """
        self.log("[DATASET] Remapping user/item IDs ...")

        id_mapping = self.id_mapping
        all_item_seqs = {}

        for user_raw, items in tqdm(
            item_seqs.items(),
            desc="Remapping IDs",
            total=len(item_seqs),
        ):
            if user_raw not in id_mapping["user2id"]:
                id_mapping["user2id"][user_raw] = len(id_mapping["id2user"])
                id_mapping["id2user"].append(user_raw)

            seq_items = []
            for item_raw in items:
                if item_raw not in id_mapping["item2id"]:
                    id_mapping["item2id"][item_raw] = len(id_mapping["id2item"])
                    id_mapping["id2item"].append(item_raw)
                seq_items.append(item_raw)

            all_item_seqs[user_raw] = seq_items

        return all_item_seqs, id_mapping

    # =========================================================
    # metadata: titles csv -> coretext / allmeta / asin_img
    # =========================================================

    def _process_titles_csv(
        self,
        input_path: str,
        output_path: str,
    ) -> Tuple[Optional[dict], Optional[dict], Optional[dict]]:
        coretext_file = os.path.join(output_path, "metadata.coretext.json")
        img_url_file = os.path.join(output_path, "metadata.asin_img.json")
        allmeta_file = os.path.join(output_path, "metadata.allmeta.json")

        if (
            os.path.exists(coretext_file)
            and os.path.exists(img_url_file)
            and os.path.exists(allmeta_file)
        ):
            self.log("[DATASET] Loaded cached metadata (coretext/img/allmeta).")
            item2meta = self._json_load(coretext_file)
            item2img = self._json_load(img_url_file)
            item2all = self._json_load(allmeta_file)
            return item2meta, item2img, item2all

        if not os.path.exists(input_path):
            raise FileNotFoundError(f"MicroLens titles file not found: {input_path}")

        item2meta: Dict[str, str] = {}
        item2allmeta: Dict[str, dict] = {}

        # 只保留训练交互里出现过的 item
        interacted_items = set(self.id_mapping["item2id"].keys())

        with open(input_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            first_row = next(reader, None)

            if first_row is None:
                raise ValueError(f"Empty titles csv file: {input_path}")

            if self._looks_like_title_header(first_row):
                header = [str(x).strip() for x in first_row]
                item_idx = self._find_column_index(
                    header,
                    ["item"],
                    default=0,
                )
                title_idx = self._find_column_index(
                    header,
                    ["title"],
                    default=1,
                )
                row_iter = reader
            else:
                item_idx, title_idx = 0, 1
                row_iter = chain([first_row], reader)

            required_max_idx = max(item_idx, title_idx)

            for row in tqdm(row_iter, desc="Reading titles.csv"):
                if not row or len(row) <= required_max_idx:
                    continue

                item_raw = str(row[item_idx]).strip()
                title = self._sanitize_text(row[title_idx])

                if not item_raw:
                    continue
                if item_raw not in interacted_items:
                    continue

                item2allmeta[item_raw] = {
                    "item": item_raw,
                    "title": title,
                }
                item2meta[item_raw] = "[Title]:\n" + title + "\n"

        # 为交互中出现,但 titles 里缺失的 item 补一个空 title,避免下游漏 item
        for item_raw in interacted_items:
            if item_raw not in item2allmeta:
                item2allmeta[item_raw] = {
                    "item": item_raw,
                    "title": "",
                }
                item2meta[item_raw] = "[Title]:\n\n"

        # 这里给出本地图片路径(相对当前 self.cache_dir)
        item2imgUrl: Dict[str, str] = {}

        self._json_dump(item2meta, coretext_file)
        self._json_dump(item2imgUrl, img_url_file)
        self._json_dump(item2allmeta, allmeta_file)

        self.log(f"[DATASET] Saved metadata.coretext.json to {coretext_file}")
        self.log(f"[DATASET] Saved metadata.asin_img.json to {img_url_file}")
        self.log(f"[DATASET] Saved metadata.allmeta.json to {allmeta_file}")

        return item2meta, item2imgUrl, item2allmeta

    # =========================================================
    # covers zip -> raw/images/{remapItemIntId}.jpg
    # =========================================================

    def _extract_covers_zip(
        self,
        zip_path: str,
        images_dir: str,
        raw_item2int: dict,
    ) -> None:
        """
        将 zip 中的 <rawItemId>.<ext> 解压并重命名到:
            {images_dir}/{remapItemIntId}.jpg

        说明:
        - 下游 tokenizer 往往按 remap 后 item int id 读取图片
        - 因此这里统一把文件名转换成 remap item id
        - 输出统一使用 .jpg 后缀
        """
        if not os.path.exists(zip_path):
            self.log(f"[WARNING] covers.zip not found, skip image extraction: {zip_path}")
            return

        marker_file = os.path.join(images_dir, "_extract_state.json")
        expected_items = len(raw_item2int)-1 # -1 for [PAD]
        existing_images = self._count_existing_images(images_dir)
        current_zip_size = os.path.getsize(zip_path)

        # 如果 marker 存在且 zip 未变化,并且图像数量没少,认为可以跳过
        if os.path.exists(marker_file):
            try:
                marker = self._json_load(marker_file)
                if (
                    marker.get("zip_path") == zip_path
                    and marker.get("zip_size") == current_zip_size
                    and marker.get("expected_items") == expected_items
                    and existing_images >= marker.get("final_image_count", 0)
                ):
                    self.log(
                        f"[DATASET] raw/images seems ready "
                        f"({existing_images} images), skip extracting covers.zip."
                    )
                    return
            except Exception:
                pass

        self.log("[DATASET] Extracting covers.zip into raw/images ...")

        valid_suffixes = {".jpg"}
        n_written = 0
        n_skipped = 0
        n_candidates = 0

        with zipfile.ZipFile(zip_path, "r") as z:
            for name in tqdm(z.namelist(), desc="Extracting covers"):
                base = os.path.basename(name)
                if not base:
                    continue

                stem, ext = os.path.splitext(base)
                if ext.lower() not in valid_suffixes:
                    continue

                raw_item = stem.strip()
                if not raw_item:
                    continue

                if raw_item not in raw_item2int:
                    n_skipped += 1
                    continue

                item_int = raw_item2int[raw_item]
                out_path = os.path.join(images_dir, f"{item_int}.jpg")

                if os.path.exists(out_path):
                    n_skipped += 1
                    continue

                n_candidates += 1

                try:
                    with z.open(name) as src, open(out_path, "wb") as dst:
                        dst.write(src.read())
                    n_written += 1
                except Exception:
                    n_skipped += 1

        final_image_count = self._count_existing_images(images_dir)

        extract_state = {
            "zip_path": zip_path,
            "zip_size": current_zip_size,
            "expected_items": expected_items,
            "final_image_count": final_image_count,
            "n_written_this_time": n_written,
            "n_candidates_this_time": n_candidates,
            "n_skipped_this_time": n_skipped,
        }
        self._json_dump(extract_state, marker_file)

        self.log(
            f"[DATASET] covers extracted: wrote={n_written}, skipped={n_skipped}, "
            f"candidates={n_candidates}, final_images={final_image_count}"
        )
