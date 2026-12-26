import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

from allrec.dataset import AbstractDataset


class MovieLens(AbstractDataset):
    """MovieLens 1M 正反馈序列，评分仅用于筛选。"""

    def __init__(self, config):
        super().__init__(config)
        if config.get("model") == "MMPGR":
            raise ValueError("MMPGR 始终需要文本和图片，MovieLens 适配器未提供图片。")
        if config.get("modality") in ("image", "multimodal"):
            raise ValueError(
                f"MovieLens 不支持 modality={config['modality']!r}，当前适配器未提供图片，请选择不依赖图片的模型或配置。"
            )
        self.category = config["category"]
        if self.category != "ML-1M":
            raise ValueError("MovieLens 仅支持 --category ML-1M")
        self.min_rating = config.get("min_rating", 5)
        if type(self.min_rating) is not int or not 1 <= self.min_rating <= 5:
            raise ValueError("min_rating 必须是 1～5 的整数")
        self._set_cache_dirs("MovieLens", self.category, f"min_rating_{self.min_rating}")
        self.archive = Path(self.source_raw_dir) / "ml-1m.zip"
        processed = Path(self.processed_dir)
        files = {
            "all_item_seqs": "all_item_seqs.json",
            "id_mapping": "id_mapping.json",
            "item2meta": "metadata.coretext.json",
            "item2allmeta": "metadata.allmeta.json",
            "stats": "statistics.json",
        }
        self.item2imgUrl = {}
        with self.accelerator.main_process_first():
            if all((processed / name).is_file() for name in files.values()):
                for attr, name in files.items():
                    with (processed / name).open(encoding="utf-8") as stream:
                        setattr(self, attr, json.load(stream))
                self._log_stats()
                return

            self._download_and_process_raw()
            processed.mkdir(parents=True, exist_ok=True)
            for attr, name in files.items():
                path = processed / name
                tmp = path.with_suffix(".tmp")
                with tmp.open("w", encoding="utf-8") as stream:
                    json.dump(getattr(self, attr), stream, ensure_ascii=False)
                tmp.replace(path)
            self._log_stats()

    def _log_stats(self):
        for message in self.stats:
            self.log(f"[DATASET] ML-1M {message}")

    @staticmethod
    def _clean_title(title):
        """只还原主标题末尾的后置冠词，保留括号中的原名、别名和年份。"""
        title = re.sub(r"\s+\)", ")", title.strip()).replace(")(", ") (")
        main, sep, suffix = title.partition(" (")
        stem, comma, article = main.rpartition(", ")
        if comma and stem and article in {"The", "A", "An", "La", "Les", "Le",
                                          "El", "Il", "Das", "Der", "L'"}:
            main = article + ("" if article == "L'" else " ") + stem
        return main + sep + suffix

    @classmethod
    def _encode_input(cls, meta):
        # 公共编码器按电影 ID 取字符串，因此只在此处将字段字典转为 JSON。
        fields = {}
        if meta["title"]:
            fields["title"] = cls._clean_title(meta["title"])
        if meta["categories"]:
            fields["genres"] = meta["categories"]
        return json.dumps(fields, ensure_ascii=False) if fields else ""

    @staticmethod
    def _five_core(events):
        # 每轮只删除交互，数量不再减少即达到稳定状态。
        while events:
            users = Counter(u for u, _, _ in events)
            items = Counter(i for _, i, _ in events)
            kept = [(u, i, t) for u, i, t in events if users[u] >= 5 and items[i] >= 5]
            if len(kept) == len(events):
                return kept
            events = kept
        raise ValueError("ML-1M 五核过滤后没有交互")

    def _download_and_process_raw(self):
        archive = self.archive
        if not archive.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            tmp = archive.with_suffix(".part")
            try:
                urlretrieve("https://files.grouplens.org/datasets/movielens/ml-1m.zip", tmp)
                with ZipFile(tmp) as data:
                    if data.testzip() is not None:
                        raise ValueError("ML-1M 下载文件损坏")
                tmp.replace(archive)
            finally:
                tmp.unlink(missing_ok=True)

        with ZipFile(archive) as data:
            events = []
            counts = Counter()
            missing = invalid = 0
            with data.open("ml-1m/ratings.dat") as ratings:
                for line in ratings:
                    fields = line.decode("ascii").strip().split("::")
                    if len(fields) == 3 or (len(fields) == 4 and not fields[2].strip()):
                        missing += 1
                        continue
                    user, item, stars, timestamp = fields
                    if stars not in ("1", "2", "3", "4", "5"):
                        invalid += 1
                        continue
                    counts[stars] += 1
                    if int(stars) >= self.min_rating:
                        events.append((user, item, int(timestamp)))
            movies = {}
            with data.open("ml-1m/movies.dat") as records:
                for line in records:
                    item, title, genres = line.decode("latin-1").rstrip().split("::")
                    movies[item] = {"title": title.strip(), "categories": [
                        g.strip() for g in genres.split("|") if g.strip()
                    ]}

        histories = defaultdict(list)
        for user, item, timestamp in self._five_core(events):
            histories[user].append((item, timestamp))

        self.item2meta, self.item2allmeta = {}, {}
        ids = self.id_mapping
        for user, history in histories.items():
            ids["user2id"][user] = len(ids["id2user"])
            ids["id2user"].append(user)
            # 时间相同时保留 ratings.dat 中的原始顺序。
            history.sort(key=lambda pair: pair[1])
            self.all_item_seqs[user] = [item for item, _ in history]
            for item, _ in history:
                if item in ids["item2id"]:
                    continue
                ids["item2id"][item] = len(ids["id2item"])
                ids["id2item"].append(item)
                meta = movies.get(item, {"title": "", "categories": []})
                self.item2allmeta[item] = meta
                self.item2meta[item] = self._encode_input(meta)

        total = sum(counts.values()) + missing + invalid
        metas = self.item2allmeta.values()
        n = len(metas)
        gaps = {
            "片名": sum(not m["title"] for m in metas),
            "年份": sum(not re.search(r"\(\d{4}\)$", m["title"]) for m in metas),
            "类型": sum(not m["categories"] for m in metas),
            "文本全空": sum(not text for text in self.item2meta.values()),
        }
        distribution = " ".join(f"{k}星={counts[k]}({counts[k]/total:.2%})" for k in "12345")
        self.stats = [
            f"原始评分记录={total} 缺失={missing}({missing/total:.2%}) "
            f"非法={invalid}({invalid/total:.2%}) {distribution}，不含未记录的行为",
            f"≥{self.min_rating}星={len(events)}({len(events)/total:.2%}) 五核后交互={self.n_interactions} "
            f"用户={len(histories)} 电影={n}",
            "五核后缺失统计 " + " ".join(f"{k}={v}({v/n:.2%})" for k, v in gaps.items()),
            f"平均片名长度(含年份)={sum(len(m['title']) for m in metas)/n:.2f}字符 "
            f"平均类型数={sum(len(m['categories']) for m in metas)/n:.2f}",
        ]
