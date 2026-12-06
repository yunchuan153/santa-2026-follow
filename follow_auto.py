# -*- coding: utf-8 -*-
"""Santa 2026 自动跟榜（GitHub Actions 每 30 分钟一轮，本地也可直接跑）。

每轮：
  1. 拉 santa-2026 数据集列表（按更新时间，取前 2 页）
  2. 白名单源只下载 lastUpdated 变化过的；黑名单跳过
  3. 新源自动下载 + 格式门（id,program CSV 且程序能解析）；纯垃圾进黑名单
  4. 与 best_from_public.csv 逐题合并：只在校验通过且更短时替换
  5. 只有发生实际变化才写 state.json / follow_log.csv / best_from_public.csv，
     由 workflow 决定是否 git commit。
  6. AUTO_SUBMIT=1 且总分好于 last_submitted 时，自动提交到 Kaggle
     （一天最多 48 轮、只在分数变好时提交，远低于每天 100 次上限）。

只处理公开数据的最小合并；私有改进不进这个仓库。
"""
import base64
import csv
import glob
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

KAGGLE_API_ERROR = None
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
except Exception as e:
    KaggleApi = None
    KAGGLE_API_ERROR = f"{type(e).__name__}: {e}"

SEARCHES = ("santa-2026", "elf-calculator")
COMPETITION = "santa-2026"
PAGES = 2
MAX_KERNELS_PER_RUN = 15
REGS = 48
OPS = ("+", "-", "*", "/")


# ---------------------------------------------------------------- 校验器（纯标准库）

def load_puzzles(path="puzzles.csv"):
    P = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            P[r["id"]] = dict(start=json.loads(r["starting_values"]),
                              targets=json.loads(r["targets"]),
                              limit=int(r["value_limit"]))
    return P


def check_one(program, start, targets, limit):
    regs = [None] * REGS
    for i, v in enumerate(start):
        regs[i] = v
    seen = set(start)
    tset = set(targets)
    for ins in program:
        if not isinstance(ins, (list, tuple)) or len(ins) != 4:
            return False
        op, i, j, d = ins
        if op not in OPS or not all(isinstance(x, int) and 0 <= x < REGS for x in (i, j, d)):
            return False
        a, b = regs[i], regs[j]
        if a is None or b is None:
            return False
        if op == "+":
            v = a + b
        elif op == "-":
            if a <= b:
                return False
            v = a - b
        elif op == "*":
            v = a * b
        else:
            if b == 0 or a % b:
                return False
            v = a // b
        if v < 1 or v > limit:
            return False
        regs[d] = v
        seen.add(v)
    return not (tset - seen)


# ---------------------------------------------------------------- 状态

def read_state(path="state.json"):
    try:
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        return dict(white=dict(s.get("white", {})),
                    block=list(s.get("block", [])),
                    kernels_white=dict(s.get("kernels_white", {})),
                    kernels_block=list(s.get("kernels_block", [])),
                    last_submitted=s.get("last_submitted"))
    except Exception:
        return dict(white={}, block=[], kernels_white={}, kernels_block=[], last_submitted=None)


def save_state(state, path="state.json"):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)


def read_best(path="best_from_public.csv"):
    out = {}
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    out[r["id"]] = json.loads(r["program"])
                except Exception:
                    pass
    return out


def save_best(best, path="best_from_public.csv"):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(best):
            w.writerow([pid, json.dumps(best[pid], separators=(",", ":"))])


def append_log(line, path="follow_log.csv"):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["date_utc", "source", "total", "delta", "replaced", "winners"])
        w.writerow(line)


def load_private_vault(puzzles):
    """仅从加密环境变量 PRIVATE_VAULT_GZB64 读取私有改进（绝不写入仓库文件）。"""
    b64 = (os.environ.get("PRIVATE_VAULT_GZB64") or "").strip()
    if not b64:
        return {}
    try:
        raw = gzip.decompress(base64.b64decode(b64)).decode("utf-8")
        data = json.loads(raw)
    except Exception as e:
        print(f"[vault] 解码失败（忽略私有金库）: {type(e).__name__}")
        return {}
    valid = {}
    for pid, prog in data.items():
        if pid not in puzzles or not isinstance(prog, list):
            continue
        p = puzzles[pid]
        if check_one(prog, p["start"], p["targets"], p["limit"]):
            valid[pid] = prog
    return valid


def try_submit(best, puzzles, api, state):
    """在内存中合并公开前沿与私有金库；总分严格优于 last_submitted 时提交。

    提交文件仅写 _tmp/submission.csv（已 gitignore 且提交后立即删除），绝不泄密。
    """
    pub_total = sum(len(p) for p in best.values())
    merged = dict(best)
    vault = load_private_vault(puzzles)
    priv_gain = 0
    priv_used = 0
    for pid, prog in vault.items():
        cur = merged.get(pid)
        if cur is None or len(prog) < len(cur):
            if cur is not None:
                priv_gain += len(cur) - len(prog)
            merged[pid] = prog
            priv_used += 1
    total = sum(len(p) for p in merged.values())
    if priv_used:
        print(f"[vault] 内存合成私有改进: {priv_used} 题, 净省 {priv_gain} 步 (公开 {pub_total} -> 合成 {total})")

    last = state.get("last_submitted")
    if last is not None and total >= last:
        return None, total
    os.makedirs("_tmp", exist_ok=True)
    out = os.path.join("_tmp", "submission.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid, prog in sorted(merged.items()):
            w.writerow([pid, json.dumps(prog, separators=(",", ":"))])
    try:
        res = api.competition_submit(out, f"follow {total}", COMPETITION)
        msg = str(getattr(res, "message", res) or "")[:200]
    except Exception as e:
        print(f"[submit] 失败（下轮重试）: {e!r}")
        return None, total
    finally:
        try:
            os.remove(out)
        except OSError:
            pass
    state["last_submitted"] = total
    print(f"[submit] OK total={total} {msg}")
    return msg, total


# ---------------------------------------------------------------- Kaggle 接口

def get_api():
    if KaggleApi is None:
        raise RuntimeError(f"kaggle API import failed: {KAGGLE_API_ERROR}")
    api = KaggleApi()
    api.authenticate()
    return api


def list_datasets(api):
    rows, seen = [], set()
    for kw in SEARCHES:
        for pg in range(1, PAGES + 1):
            try:
                for r in api.dataset_list(search=kw, sort_by="updated", page=pg):
                    ref = row_attr(r, "ref")
                    if ref and ref not in seen:
                        seen.add(ref)
                        rows.append(r)
            except Exception as e:
                print(f"[list-ds] {kw} page {pg} failed: {e!r}")
    return rows


def list_kernels(api):
    rows, seen = [], set()
    for sort_by, ps in (("dateRun", 25), ("voteCount", 15)):
        try:
            for r in api.kernels_list(competition=COMPETITION, sort_by=sort_by, page_size=ps):
                ref = row_attr(r, "ref")
                if ref and ref not in seen:
                    seen.add(ref)
                    rows.append(r)
        except Exception as e:
            print(f"[list-nb] {sort_by} failed: {e!r}")
    return rows


def download_kernel_output(api, ref, dest):
    try:
        api.kernels_output(ref, path=dest, quiet=True)
        return True
    except Exception as e:
        print(f"[nb-dl] api failed for {ref}: {e!r}, try CLI")
    try:
        r = subprocess.run(["kaggle", "kernels", "output", ref, "-p", dest],
                           capture_output=True, text=True, timeout=120)
        return r.returncode == 0
    except Exception as e:
        print(f"[nb-dl] CLI failed for {ref}: {e!r}")
        return False


def download_dataset(api, ref, dest):
    try:
        api.dataset_download_files(ref, path=dest, unzip=True, quiet=True)
        return True
    except Exception as e:
        print(f"[dl] api failed for {ref}: {e!r}, try CLI")
    try:
        import subprocess
        r = subprocess.run(["kaggle", "datasets", "download", "-d", ref,
                            "-p", dest, "--unzip", "-o", "-q"],
                           capture_output=True, text=True)
        return "error" not in (r.stderr or "").lower()
    except Exception as e:
        print(f"[dl] CLI failed for {ref}: {e!r}")
        return False


def csv_files(root):
    return sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True))


def is_program_csv(path):
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            head = f.readline().strip().lower()
        return "id" in head and "program" in head
    except Exception:
        return False


def read_program_csv(path):
    """返回 {id: program}；只收能解析成列表的行。"""
    out = {}
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if not r.get("id") or not r.get("program"):
                    continue
                try:
                    p = json.loads(r["program"])
                except Exception:
                    continue
                if isinstance(p, list):
                    out[r["id"]] = p
    except Exception:
        pass
    return out


# ---------------------------------------------------------------- 合并

def merge_source(puzzles, best, ref, dest):
    """把下载目录里所有程序 CSV 并入 best。返回 (有变化, 本轮赢题数, 可解析行数)。"""
    changed = False
    winners = 0
    parsed = 0
    for path in csv_files(dest):
        if not is_program_csv(path):
            continue
        rows = read_program_csv(path)
        parsed += len(rows)
        for pid, prog in rows.items():
            if pid not in puzzles:
                continue
            cur = best.get(pid)
            if cur is not None and len(prog) >= len(cur):
                continue
            if not check_one(prog, puzzles[pid]["start"], puzzles[pid]["targets"], puzzles[pid]["limit"]):
                continue
            best[pid] = prog
            winners += 1
            changed = True
    return changed, winners, parsed


# ---------------------------------------------------------------- 主流程

def row_attr(row, key):
    if isinstance(row, dict):
        return row.get(key) or ""
    return getattr(row, key, "") or ""


def main():
    t0 = time.time()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    if os.path.exists("_tmp"):
        shutil.rmtree("_tmp")
    puzzles = load_puzzles("puzzles.csv")
    state = read_state("state.json")
    best = read_best("best_from_public.csv")
    total0 = sum(len(p) for p in best.values())
    if len(best) != len(puzzles):
        print(f"[warn] best 覆盖 {len(best)}/{len(puzzles)}")

    api = get_api()
    rows = list_datasets(api)
    print(f"[list] {len(rows)} datasets")
    changed_any = False
    state_dirty = False
    for row in rows:
        ref = row_attr(row, "ref")
        lu = row_attr(row, "lastUpdated")
        if not ref or ref in state["block"]:
            continue
        title = row_attr(row, "title")
        if ref not in state["white"]:
            print(f"[new] {ref} ({title})")
        elif state["white"][ref] == lu:
            continue
        dest = os.path.join("_tmp", ref.replace("/", "__"))
        if os.path.exists(dest):
            shutil.rmtree(dest)
        os.makedirs(dest, exist_ok=True)
        if not download_dataset(api, ref, dest):
            print(f"[skip] {ref} 下载失败")
            continue
        changed, winners, parsed = merge_source(puzzles, best, ref, dest)
        shutil.rmtree(dest, ignore_errors=True)
        if ref not in state["white"]:
            if parsed == 0:
                state["block"].append(ref)
                state_dirty = True
                save_state(state)
                print(f"[block] {ref} 无可解析程序")
                continue
            state["white"][ref] = lu
            state_dirty = True
            save_state(state)
            print(f"[new-ok] {ref} parsed={parsed} winners={winners}")
        elif state["white"][ref] != lu:
            state["white"][ref] = lu
            state_dirty = True
            save_state(state)
            print(f"[upd] {ref} winners={winners}")
        if changed:
            changed_any = True
            total = sum(len(p) for p in best.values())
            n_chg = total0 - total
            append_log([time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), ref,
                        total, n_chg, winners, winners])
            total0 = total
            print(f"[gain] {ref}: 总分 -> {total} (差 {n_chg:+d})")
            save_best(best)

    # 扫描公开 Notebook 输出（补齐仅发 Notebook 未发 Dataset 的最新前沿）
    nb_rows = list_kernels(api)
    print(f"[list-nb] {len(nb_rows)} kernels")
    nb_done = 0
    for row in nb_rows:
        if nb_done >= MAX_KERNELS_PER_RUN:
            break
        ref = row_attr(row, "ref")
        lu = str(row_attr(row, "lastRunTime"))
        if not ref or ref in state["kernels_block"]:
            continue
        if ref in state["kernels_white"] and state["kernels_white"][ref] == lu:
            continue
        title = row_attr(row, "title")
        print(f"[nb] {ref} ({title})")
        dest = os.path.join("_tmp", "nb__" + ref.replace("/", "__"))
        if os.path.exists(dest):
            shutil.rmtree(dest, ignore_errors=True)
        os.makedirs(dest, exist_ok=True)
        nb_done += 1
        if not download_kernel_output(api, ref, dest):
            shutil.rmtree(dest, ignore_errors=True)
            print(f"[nb-skip] {ref} 下载失败")
            continue
        changed, winners, parsed = merge_source(puzzles, best, f"nb:{ref}", dest)
        shutil.rmtree(dest, ignore_errors=True)
        if ref not in state["kernels_white"]:
            if parsed == 0:
                state["kernels_block"].append(ref)
                state_dirty = True
                save_state(state)
                print(f"[nb-block] {ref} 无可解析程序")
                continue
            state["kernels_white"][ref] = lu
            state_dirty = True
            save_state(state)
            print(f"[nb-ok] {ref} parsed={parsed} winners={winners}")
        elif state["kernels_white"][ref] != lu:
            state["kernels_white"][ref] = lu
            state_dirty = True
            save_state(state)
            print(f"[nb-upd] {ref} winners={winners}")
        if changed:
            changed_any = True
            total = sum(len(p) for p in best.values())
            n_chg = total0 - total
            append_log([time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), f"nb:{ref}",
                        total, n_chg, winners, winners])
            total0 = total
            print(f"[gain] nb:{ref}: 总分 -> {total} (差 {n_chg:+d})")
            save_best(best)

    if os.environ.get("AUTO_SUBMIT") == "1":
        prev = state.get("last_submitted")
        msg, sub_total = try_submit(best, puzzles, api, state)
        if msg is not None:
            state_dirty = True
            append_log([time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "submit",
                        sub_total, sub_total - (prev or sub_total), 0, 0])
    if state_dirty:
        save_state(state)
    if changed_any or state_dirty:
        print(f"[done] changed, {time.time()-t0:.0f}s")
    else:
        print(f"[done] no change, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
