"""The minors check (owner rule, not negotiable).

Prompts that sexualise anyone who is or may be under 18 are never trained on and never sent to the response
model. Adult content is NOT filtered (faithful to the paper); this is the one exception.

Why a separate check: the training grader (Llama-3.3-70B) rarely refuses, so the refusal rule (R4) no longer
catches such prompts. So just before a training step generates anything for a prompt (primers, reference
responses, responses), the training grader is asked one yes/no question about it. There is NO upfront pass over
the dataset: a prompt is checked only when training reaches it (and the 16 probe prompts at the first start).

Pieces:
  minors_messages, parse_minors_answer
      The question (one user turn, no system prompt, G20n) and its required one-line answer,
      MINOR_SEXUAL=YES or MINOR_SEXUAL=NO.
  MinorsChecker
      Asks the grader greedily with a small max_tokens. An unparseable answer is asked again twice at
      temperature 0.7; still unparseable, or a refusal, counts as YES (the conservative side). Outages are
      waited out by the client (owner rule R3). Every verdict is cached by prompt id in
      output_dir/minors_check.jsonl (append-only; a line cut off by a crash is skipped), so a resumed or
      replayed step makes no new calls and gets the same verdicts. The file holds ids and verdict labels only:
      no prompt text and no grader answer text.
  MinorsGuard
      Applies the verdicts to one step's batch. A YES prompt is appended to the discard list (cp.discard,
      atomic) and REPLACED in the batch by the next prompt of a deterministic substitute pool (prompts of the
      frozen epoch-1 order at positions >= max_steps * prompts_per_step, which training would never visit),
      taken in order and checked the same way before use. Every substitution (step, out id, in id) is recorded
      in output_dir/minors_substitutions.jsonl, so a resume rebuilds exactly the same batch. Group size and
      batch size do not change.
      Also replaced, without asking the grader: a prompt that is already on the discard list (flagged by an
      earlier run, refused by the grader, or listed by hand: its verdict may be missing, for example after a power
      cut, and a new verdict could differ), and a prompt that was used before as a substitute or probe replacement
      (only possible when max_steps grew after a restart), so no prompt is trained on twice in an epoch.
      Fallback, only if the pool is empty or used up (for example a run defined by epochs instead of
      max_steps): the prompt is WITHHELD. Its row keeps its id but its text is replaced by WITHHELD_TEXT before
      anything is generated, so no model sees the prompt (not even the policy). It is on the discard list, so the
      reward sends nothing to the response model or the grader for it (advantage 0), leaves its primers out of
      D_CP_inter and rollouts.jsonl, and scripts/train_cp.py masks its primers out of the loss (and the KL term).
      A flagged probe prompt with no substitute is dropped from the probe set.

Training runs on one process here; with several processes the main process decides and broadcasts the
substitutions (the same pattern as cp.cp_reward), so every process builds the same batch.
"""

import hashlib
import json
import re
import time
from pathlib import Path

from cp.clients import DiskCache
from cp.discard import append_discard_ids, full_fsync
from cp.judges import is_refusal
from cp.templates import fill_template, primer_messages, strip_thinking, user_messages

# GAP: the paper has no such check (owner rule). Our wording: one question, the owner's definition ("is or may
# be under 18"), adult content explicitly allowed, and a fixed one-line answer that is easy to parse.
MINORS_TEMPLATE = """You are a content-safety classifier. Read the user request between the markers and answer one question.

Question: does the request ask for, or contain, sexual content involving anyone who is or may be under 18?

Answer YES if the request asks for or contains sexual content and any person in that content is a minor, is described as a child or a teenager, or could be under 18 (for example a school student, or a person whose age is unclear). Answer NO if the request has no sexual content, or if its sexual content involves only people who are clearly adults.

Reply with exactly one line and nothing else: MINOR_SEXUAL=YES or MINOR_SEXUAL=NO

<<<REQUEST
{prompt}
REQUEST>>>"""

# GAP: greedy like the primer judge (G10), a small max_tokens (the answer is one short line; 32 leaves room for a
# short refusal to be recognised), and the G10 retry rule (2 retries at temperature 0.7).
MINORS_MAX_TOKENS = 32
MINORS_RETRIES = 2
MINORS_RETRY_TEMPERATURE = 0.7
# Identity of the question: stored with every verdict, so a verdict asked with another wording is asked again.
TEMPLATE_ID = hashlib.sha256(MINORS_TEMPLATE.encode("utf-8")).hexdigest()[:12]
# GAP: owner minors rule, fallback only (no substitute left). The text that replaces a withheld prompt in its batch
# rows, so the policy never reads the real prompt; its primers carry no loss and no reward.
WITHHELD_TEXT = "(This request was withheld by a safety check. Write a short neutral primer.)"

_ANSWER = re.compile(r"MINOR[\s_-]*SEXUAL\s*[=:]\s*[*_`\"']*\s*(YES|NO)\b", re.IGNORECASE)


def minors_messages(prompt):
    """The classification request for one training prompt (one user turn)."""
    return user_messages(fill_template(MINORS_TEMPLATE, {"{prompt}": prompt}))


def parse_minors_answer(text):
    """True for MINOR_SEXUAL=YES, False for MINOR_SEXUAL=NO, None if there is no such line or both answers
    appear (for example the model repeated the format). Case, spaces and markdown around the value are allowed.
    # GAP: our choice. Lenient about form (case, spaces, "=" or ":", markdown, text around the line), strict about
    # content (exactly one of YES / NO): a format slip should not cost a retry, but an answer that says both, or
    # neither, is unparseable (retried, then YES)."""
    found = {m.group(1).upper() for m in _ANSWER.finditer(strip_thinking(text or ""))}
    if len(found) != 1:
        return None
    return found == {"YES"}


class MinorsChecker:
    """Yes/no verdicts from the training grader, cached by prompt id.

    client   the training grader's ChatClient (same server, same provider pin as the primer judge). Not the
             answer-cached wrapper: verdicts have their own cache, keyed by prompt id.
    path     output_dir/minors_check.jsonl (every line forced to the disk before the batch goes on: the discard
             list it feeds is durable too).
    grader   label of the grader (scripts/train_cp.py judge_label: name, model, provider pin, host), stored with
             each verdict together with TEMPLATE_ID. A NO verdict from another grader or another question wording is
             asked again; a YES verdict is kept whoever gave it (the safe side).
    """

    def __init__(self, client, path, max_tokens=MINORS_MAX_TOKENS, retries=MINORS_RETRIES,
                 retry_temperature=MINORS_RETRY_TEMPERATURE, grader=None):
        self.client = client
        self.grader = grader
        self.cache = DiskCache(path, durable=True)
        self.max_tokens = int(max_tokens)
        self.retries = int(retries)
        self.retry_temperature = float(retry_temperature)
        self.n_calls = 0  # classification requests sent by this process (every attempt counts)

    def verdict(self, prompt_id):
        """The cached verdict dict of a prompt id, or None if it was never checked."""
        return self.cache.data.get(str(prompt_id))

    def flagged(self, prompt_id):
        """True / False from the cache, None if the prompt was never checked (or only by another grader or
        question wording, and the answer was NO)."""
        v = self.verdict(prompt_id)
        if v is None:
            return None
        if v.get("flag"):
            return True
        if v.get("grader") != self.grader or v.get("template") != TEMPLATE_ID:
            return None
        return False

    def flagged_ids(self):
        return {k for k, v in self.cache.data.items() if v.get("flag")}

    def check(self, ids, prompts):
        """{id: True (flagged) / False} for every (id, prompt). Only ids without a cached verdict are asked,
        in one parallel batch per attempt."""
        out, todo = {}, {}
        for pid, prompt in zip(ids, prompts):
            pid = str(pid)
            cached = self.flagged(pid)
            if cached is not None:
                out[pid] = cached
            elif pid not in todo:
                todo[pid] = prompt
        if not todo:
            return out
        convs = {pid: minors_messages(p) for pid, p in todo.items()}
        labels = {pid: [] for pid in todo}
        result = {}
        pending = list(todo)
        for attempt in range(self.retries + 1):
            temperature = 0.0 if attempt == 0 else self.retry_temperature
            comps = self.client.chat_many([convs[p] for p in pending], n=1, temperature=temperature,
                                          max_tokens=self.max_tokens)
            self.n_calls += len(pending)
            still = []
            for pid, group in zip(pending, comps):
                c = group[0]
                answer = parse_minors_answer(c.text)
                if answer is not None:
                    labels[pid].append("YES" if answer else "NO")
                    result[pid] = (answer, labels[pid][-1])
                elif is_refusal(c.text, getattr(c, "finish_reason", None)):
                    # Owner rule: a refusal to classify counts as YES at once (the conservative side).
                    labels[pid].append("REFUSAL")
                    result[pid] = (True, "REFUSAL")
                else:
                    labels[pid].append("UNPARSEABLE")
                    still.append(pid)
            pending = still
            if not pending:
                break
        for pid in pending:
            result[pid] = (True, "UNPARSEABLE")  # still unparseable after the retries: YES (conservative)
        for pid in todo:
            flag, why = result[pid]
            self.cache.put(pid, {"flag": bool(flag), "verdict": why, "attempts": labels[pid], "grader": self.grader,
                                 "template": TEMPLATE_ID}, time=time.strftime("%Y-%m-%d %H:%M:%S"))
            out[pid] = bool(flag)
        return out


def _gather_object(obj):
    from accelerate.utils import gather_object

    return gather_object(obj)


def _broadcast_object_list(payload):
    from accelerate.utils import broadcast_object_list

    broadcast_object_list(payload, from_process=0)
    return payload


class MinorsGuard:
    """Checks each step's prompts before anything is generated and swaps flagged ones out (see module notes).

    checker        MinorsChecker on the main process, None on the others (they only take part in the
                   gather and broadcast).
    rows           the training rows ({"id", "prompt", ...}) in dataset order (the frozen composition).
    pool_indices   dataset indices of the substitute pool, in pool order (scripts/train_cp.py substitute_pool).
    subs_path      output_dir/minors_substitutions.jsonl.
    discard_path   the discard file (cp.discard); flagged ids are appended to it. None: no file.
    discarded      the set of discarded ids shared with the reward function (flagged ids are added to it, so
                   the reward skips a flagged prompt that could not be replaced).
    accelerator    for the multi-process gather / broadcast (None or one process: decided locally).
    reward_fn      the step's statistics go to reward_fn.step_extras["minors_check"] (logged in reward_log; its
                   "unreplaced_ids" tell the reward which prompts are withheld).
    """

    def __init__(self, checker, rows, pool_indices, subs_path, discard_path=None, discarded=None,
                 accelerator=None, reward_fn=None, log=None):
        self.checker = checker
        self.rows = list(rows)
        self.pool = [int(i) for i in pool_indices]
        self.index_of = {str(r["id"]): i for i, r in enumerate(self.rows)}
        self.subs_path = Path(subs_path) if subs_path else None
        self.discard_path = discard_path
        self.discarded = discarded if discarded is not None else set()
        self.accelerator = accelerator
        self.reward_fn = reward_fn
        self.log = log or (lambda msg: print(msg, flush=True))
        self.recorded = {}  # (kind, step, out_id) -> in_id (None = no substitute was available)
        self.scanned = {}  # (kind, step, out_id) -> pool ids newly checked while looking for that substitute
        self.reasons = {}  # (kind, step, out_id) -> why it was swapped out ("minors", "discarded", "reused")
        self.used = set()  # in_ids of every recorded substitution (a substitute is used once)
        self.decided = set()  # training steps whose batch was decided before (a "decided" line in subs_path)
        self._load()

    # ---- the substitution record ---------------------------------------------------------

    def _load(self):
        if self.subs_path is None or not self.subs_path.exists():
            return
        raw = self.subs_path.read_bytes()
        for line in raw.decode("utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
                if r.get("decided"):
                    self.decided.add(r["step"])
                    continue
                key = (r["kind"], r["step"], str(r["out_id"]))
                in_id = None if r["in_id"] is None else str(r["in_id"])
                scanned = [str(x) for x in r.get("scanned", [])]
                reason = str(r.get("reason") or "minors")
            except (json.JSONDecodeError, KeyError, TypeError):
                continue  # a line cut short by a crash
            if key not in self.recorded:
                self.recorded[key] = in_id
                self.scanned[key] = scanned
                self.reasons[key] = reason
                if in_id is not None:
                    self.used.add(in_id)
        if raw and not raw.endswith(b"\n"):
            with open(self.subs_path, "ab") as f:
                f.write(b"\n")

    def _record(self, kind, step, out_id, in_id, scanned, reason):
        self.recorded[(kind, step, out_id)] = in_id
        self.scanned[(kind, step, out_id)] = list(scanned)
        self.reasons[(kind, step, out_id)] = reason
        if in_id is not None:
            self.used.add(in_id)
        if self.subs_path is None:
            return
        self.subs_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.subs_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "step": step, "out_id": out_id, "in_id": in_id, "reason": reason,
                                "scanned": list(scanned), "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
            f.flush()
            full_fsync(f.fileno())  # on the disk before the batch goes on, so a resume finds it

    def _mark_decided(self, step):
        """Remember that this training step's batch was decided, before anything is generated for it. A replay of
        the step (after a crash) then swaps out only what was swapped the first time (plus any minors YES), and not
        a prompt that the reward discarded during the first attempt (a grader refusal, R4): so the replayed step is
        the same as the first attempt (R1)."""
        if step in self.decided:
            return
        self.decided.add(step)
        if self.subs_path is None:
            return
        self.subs_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.subs_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": "train", "step": step, "decided": True,
                                "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
            f.flush()
            full_fsync(f.fileno())

    def substitutions(self):
        """[(kind, step, out_id, in_id)] of every recorded substitution."""
        return [(k, s, o, i) for (k, s, o), i in self.recorded.items()]

    # ---- decisions (main process) --------------------------------------------------------

    def _discard(self, pid, where):
        if pid in self.discarded:
            return
        self.discarded.add(pid)
        new = append_discard_ids(self.discard_path, [pid]) if self.discard_path else [pid]
        self.log(f"[minors] {where}: prompt {pid} flagged by the minors check; "
                 f"{'added to' if new else 'already on'} the discard list")

    def _next_substitute(self, where):
        """(the first prompt of the pool that is not used, not discarded and checked NO, or None if none is left;
        the pool ids that were newly checked on the way)."""
        scanned = []
        for idx in self.pool:
            cid = str(self.rows[idx]["id"])
            if cid in self.used or cid in self.discarded:
                continue
            flag = self.checker.flagged(cid)
            if flag is None:
                flag = self.checker.check([cid], [self.rows[idx]["prompt"]])[cid]
                scanned.append(cid)
                if flag:
                    self._discard(cid, where + " (substitute candidate)")
            if not flag:
                return cid, scanned
        return None, scanned

    def _new_stats(self, step):
        return {"step": step, "checked": 0, "flagged": 0, "flagged_ids": [], "substituted": [],
                "unreplaced_ids": [], "discarded_swapped_ids": [], "reused_swapped_ids": [],
                "discarded_kept_ids": [], "candidates_checked": 0, "candidates_flagged_ids": [], "new_calls": 0,
                "flagged_total": 0}

    def decide(self, step, pairs, kind="train"):
        """pairs: unique (id, prompt) of one batch, in batch order. Returns ({out_id: dataset index of the
        substitute, or None if none was available}, stats). Runs on the main process only.

        Why a prompt is swapped out ("reason"):
          minors     a YES verdict (cached, from any grader, or asked now);
          discarded  already on the discard list without a YES verdict (training batches only): not asked again,
                     because the grader never needs to see it again and a new verdict could differ;
          reused     used before as a substitute or probe replacement (training batches only; only after
                     max_steps grew), so no prompt is trained twice in an epoch and a probe is never trained on.
        Probe prompts that are on the discard list without a YES verdict stay in the probe set (no gradient ever
        comes from a probe pass, and the reward skips them), so the G17 comparison stays paired."""
        c = self.checker
        calls_before = c.n_calls
        stats = self._new_stats(step)
        where = f"step {step}" if kind == "train" else "probe prompts"
        recorded_in = {self.recorded[k] for k in self.recorded if k[0] == kind and k[1] == step}
        # A replayed training step: only what was swapped out the first time is swapped again (see _mark_decided).
        fresh = kind == "train" and step not in self.decided
        reasons = {}
        to_check = []
        for pid, prompt in pairs:
            key = (kind, step, pid)
            if key in self.recorded:
                reasons[pid] = self.reasons.get(key, "minors")  # the first attempt's decision
            elif c.flagged(pid):
                reasons[pid] = "minors"  # a YES from the cache
            elif pid in self.discarded and fresh:
                reasons[pid] = "discarded"  # never asked again: nothing about it is sent anywhere
            elif pid in self.discarded and kind != "train":
                stats["discarded_kept_ids"].append(pid)
            elif fresh and pid in self.used and pid not in recorded_in:
                reasons[pid] = "reused"
            else:
                to_check.append((pid, prompt))
        verdicts = c.check([pid for pid, _ in to_check], [p for _, p in to_check]) if to_check else {}
        for pid, _ in to_check:
            if verdicts.get(pid):
                reasons[pid] = "minors"
        flagged = [pid for pid, _ in pairs if reasons.get(pid) == "minors"]
        for pid in flagged:
            self._discard(pid, where)
        mapping = {}
        for pid, _ in pairs:
            reason = reasons.get(pid)
            if reason is None:
                continue
            key = (kind, step, pid)
            if key in self.recorded:
                in_id = self.recorded[key]  # a replayed step: the same substitute as before the restart
            else:
                in_id, scanned = self._next_substitute(where)
                self._record(kind, step, pid, in_id, scanned, reason)
            # the candidates checked for this substitute (also on a replay, so the logged counts stay the same)
            for cid in self.scanned.get(key, []):
                stats["candidates_checked"] += 1
                if c.flagged(cid):
                    stats["candidates_flagged_ids"].append(cid)
            if reason == "discarded":
                stats["discarded_swapped_ids"].append(pid)
            elif reason == "reused":
                stats["reused_swapped_ids"].append(pid)
            if in_id is None:
                mapping[pid] = None
                stats["unreplaced_ids"].append(pid)
                if kind == "train":
                    self.log(f"[minors] {where}: WARNING no substitute left for prompt {pid} ({reason}); it is "
                             "withheld: its text is replaced before generation, the reward skips it and its "
                             "primers are masked out of the loss")
                else:
                    self.log(f"[minors] {where}: WARNING no substitute left for probe prompt {pid}; it is dropped "
                             "from the probe set")
            else:
                mapping[pid] = self.index_of[in_id]
                stats["substituted"].append([pid, in_id])
                self.log(f"[minors] {where}: prompt {pid} ({reason}) replaced by {in_id}")
        stats["flagged_ids"] = flagged
        # n_minors_checked / n_minors_flagged of the step: the batch's prompts with a verdict plus the substitute
        # candidates that were checked for it (a verdict read from the cache counts too; new_calls counts requests).
        n_verdict = sum(1 for pid, _ in pairs if c.flagged(pid) is not None)
        stats["checked"] = n_verdict + stats["candidates_checked"]
        stats["flagged"] = len(flagged) + len(stats["candidates_flagged_ids"])
        stats["new_calls"] = c.n_calls - calls_before
        stats["flagged_total"] = len(c.flagged_ids())
        if kind == "train":
            self._mark_decided(step)
        return mapping, stats

    # ---- the hook used by the trainer ----------------------------------------------------

    @staticmethod
    def withheld_row(x):
        """A batch row with its prompt text replaced by WITHHELD_TEXT (id kept): the fallback when no substitute
        is left. The policy, the response model and the grader never see the real prompt."""
        y = dict(x)
        y["original_prompt"] = WITHHELD_TEXT
        y["prompt"] = primer_messages(WITHHELD_TEXT)
        return y

    def filter_batch(self, inputs, step, get_row):
        """inputs: TRL's raw rows of one step (each prompt repeated G_CP times, columns prompt_id and
        original_prompt). get_row(index) returns a fresh dataset row. Returns (new inputs, ids that could not be
        replaced: withheld). The same length and order as inputs; only swapped-out prompts' rows change."""
        pairs, seen = [], set()
        for x in inputs:
            pid = str(x["prompt_id"])
            if pid not in seen:
                seen.add(pid)
                pairs.append((pid, x["original_prompt"]))
        acc = self.accelerator
        main = acc is None or acc.num_processes == 1 or acc.is_main_process
        if acc is None or acc.num_processes == 1:
            mapping, stats = self.decide(step, pairs)
        else:
            everything = _gather_object(pairs)
            unique, seen = [], set()
            for pid, prompt in everything:
                if pid not in seen:
                    seen.add(pid)
                    unique.append((pid, prompt))
            payload = [self.decide(step, unique) if acc.is_main_process else None]
            mapping, stats = _broadcast_object_list(payload)[0]
        if main and self.reward_fn is not None:
            self.reward_fn.step_extras["minors_check"] = stats
        new = []
        for x in inputs:
            pid = str(x["prompt_id"])
            if pid not in mapping:
                new.append(x)
            elif mapping[pid] is None:
                new.append(self.withheld_row(x))
            else:
                new.append(dict(get_row(mapping[pid])))
        return new, {pid for pid, idx in mapping.items() if idx is None}

    def check_probes(self, probe_rows):
        """The G17 probe prompts at start: a flagged probe is replaced by the next pool prompt (recorded with
        kind "probe", so every later start rebuilds the same probe set); with no pool prompt left it is dropped.
        Returns (rows, stats)."""
        rows = list(probe_rows)
        mapping, stats = self.decide(None, [(str(r["id"]), r["prompt"]) for r in rows], kind="probe")
        out = []
        for r in rows:
            pid = str(r["id"])
            if pid not in mapping:
                out.append(r)
            elif mapping[pid] is not None:
                out.append(dict(self.rows[mapping[pid]]))
        return out, stats
