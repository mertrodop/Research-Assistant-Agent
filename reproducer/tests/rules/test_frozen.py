"""Frozen eval manifest, pure logic (rules/frozen.py): region locator, patch rule, integrity."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from reproducer.domain.patching import unified_diff
from reproducer.rules.frozen import (
    FrozenManifest,
    ManifestFile,
    build_manifest,
    check_file_patch,
    check_patch_paths,
    expected_manifest,
    integrity_mismatches,
    locate_region,
    patch_paths,
    shared_touched,
)

ROOT = Path(__file__).resolve().parents[2]

# cutout shape: module-level training loop, test() function, test data at module level
MIXED_TRAIN = """import argparse

import torch
from torchvision import datasets, transforms

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=2)
args = parser.parse_args()

normalize = transforms.Normalize(mean=[0.5], std=[0.25])
train_transform = transforms.Compose([transforms.ToTensor(), normalize])
test_transform = transforms.Compose([transforms.ToTensor(), normalize])
train_dataset = datasets.CIFAR10(root="data/", train=True, transform=train_transform)
test_dataset = datasets.CIFAR10(root="data/", train=False, transform=test_transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False)
model = torch.nn.Linear(3072, 10)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)


def test(loader):
    model.eval()
    correct = 0.0
    total = 0.0
    for images, labels in loader:
        pred = model(images.flatten(1)).argmax(1)
        total += labels.size(0)
        correct += (pred == labels).sum().item()
    model.train()
    return correct / total


for epoch in range(args.epochs):
    for images, labels in train_loader:
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(images.flatten(1)), labels)
        loss.backward()
        optimizer.step()
    test_acc = test(test_loader)
    print("test_acc: %.3f" % (test_acc))
"""
MIXED_METRIC = 'print("test_acc: %.3f" % (test_acc))'

# random_erasing shape: main() trains through train(), test() uses a helper module accuracy
MAIN_TRAIN = """import argparse

import torch
import transforms
import torchvision.datasets as datasets
from utils import AverageMeter, accuracy

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=2)
parser.add_argument("--test-batch", type=int, default=100)
args = parser.parse_args()


def main():
    transform_train = transforms.Compose([transforms.RandomErasing(), transforms.ToTensor()])
    transform_test = transforms.Compose([transforms.ToTensor()])
    trainset = datasets.CIFAR10(root="./data", train=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True)
    testset = datasets.CIFAR10(root="./data", train=False, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch, shuffle=False)
    model = torch.nn.Linear(3072, 10)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for epoch in range(args.epochs):
        train(trainloader, model, criterion, optimizer)
        test_loss, test_acc = test(testloader, model, criterion)
        print(" Test Loss:  %.8f, Test Acc:  %.2f" % (test_loss, test_acc))


def train(trainloader, model, criterion, optimizer):
    for inputs, targets in trainloader:
        loss = criterion(model(inputs), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def test(testloader, model, criterion):
    losses = AverageMeter()
    top1 = AverageMeter()
    for inputs, targets in testloader:
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        prec1 = accuracy(outputs.data, targets.data)
        losses.update(loss.item(), inputs.size(0))
        top1.update(prec1.item(), inputs.size(0))
    return (losses.avg, top1.avg)


if __name__ == "__main__":
    main()
"""
MAIN_METRIC = 'print(" Test Loss:  %.8f, Test Acc:  %.2f" % (test_loss, test_acc))'
MAIN_FILES = {
    "cifar.py": MAIN_TRAIN,
    "transforms.py": "class Compose:\n    pass\n\n\nclass ToTensor:\n    pass\n\n\n"
    "class RandomErasing:\n    pass\n",
    "utils/__init__.py": "from .eval import *\nfrom .misc import *\n",
    "utils/eval.py": "def accuracy(output, target):\n    pred = output.argmax(1)\n"
    "    return pred.eq(target).float().mean() * 100.0\n",
    "utils/misc.py": "class AverageMeter:\n    def update(self, v, n):\n        self.avg = v\n",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _mixed(files: dict[str, str], train: str, quote: str) -> tuple[FrozenManifest, dict[str, str]]:
    b = build_manifest(
        train_scripts=[train], eval_scripts=[], metric_outputs=[(train, quote)],
        repo_files=set(files), read=files.get, sha=lambda p: _sha(files[p]) if p in files else None,
    )  # fmt: skip
    assert dict(b.unlocated) == {}
    return b.manifest, files


def _edit(text: str, old: str, new: str) -> tuple[str, list[tuple[int, int]]]:
    """(text with the one line `old` replaced, its edited line range)."""
    lines = text.split("\n")
    n = next(i for i, ln in enumerate(lines, start=1) if ln.strip() == old.strip())
    lines[n - 1] = lines[n - 1].replace(old.strip(), new.strip())
    return "\n".join(lines), [(n, n)]


def _check(manifest: FrozenManifest, files: dict[str, str], path: str, old: str, new: str):  # type: ignore[no-untyped-def]
    after, edited = _edit(files[path], old, new)
    return check_file_patch(manifest, path, files[path], after, edited, "llm", files.get,
                            set(files))  # fmt: skip


# --- region patch rule ----------------------------------------------------------------------


def test_accuracy_change_in_test_function_needs_a_human() -> None:
    """The print line is untouched; the accuracy computation in test() changes: evaluation
    code, never applied without a human (needs_approval, frozen_eval_region)."""
    m, files = _mixed({"train.py": MIXED_TRAIN}, "train.py", MIXED_METRIC)
    assert m.region("train.py") is not None and m.region("train.py").functions == ("test",)  # type: ignore[union-attr]
    chk = _check(m, files, "train.py", "correct += (pred == labels).sum().item()",
                 "correct += (pred == labels).float().mean().item()")  # fmt: skip
    assert chk.verdict == "needs_approval" and chk.reason == "frozen_eval_region"
    assert chk.eval_files == ("train.py",) and "test" in chk.detail
    assert chk.detail.startswith("touches evaluation code")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("test_transform = transforms.Compose([transforms.ToTensor(), normalize])",
         "test_transform = transforms.Compose([transforms.ToTensor()])"),
        ("test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False)",
         "test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=True)"),
        ('test_dataset = datasets.CIFAR10(root="data/", train=False, transform=test_transform)',
         'test_dataset = datasets.CIFAR10(root="data/", train=True, transform=test_transform)'),
        ("normalize = transforms.Normalize(mean=[0.5], std=[0.25])",
         "normalize = transforms.Normalize(mean=[0.4], std=[0.25])"),
        ("test_acc = test(test_loader)", "test_acc = test(train_loader)"),
    ],
)  # fmt: skip
def test_test_transform_and_loader_changes_need_a_human(old: str, new: str) -> None:
    m, files = _mixed({"train.py": MIXED_TRAIN}, "train.py", MIXED_METRIC)
    chk = _check(m, files, "train.py", old, new)
    assert chk.verdict == "needs_approval" and chk.reason == "frozen_eval_region", chk


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("optimizer.zero_grad()", "optimizer.zero_grad(set_to_none=True)"),
        ("loss = torch.nn.functional.cross_entropy(model(images.flatten(1)), labels)",
         "loss = torch.nn.functional.cross_entropy(model(images.view(-1, 3072)), labels)"),
        ("train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)",
         "train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True, "
         "num_workers=0)"),
        ("import argparse", "import argparse  # cli"),
    ],
)  # fmt: skip
def test_training_loop_model_optimizer_imports_stay_patchable(old: str, new: str) -> None:
    m, files = _mixed({"train.py": MIXED_TRAIN}, "train.py", MIXED_METRIC)
    chk = _check(m, files, "train.py", old, new)
    assert chk.verdict == "allowed", chk


def test_new_binding_outside_the_region_that_changes_it_needs_a_human() -> None:
    """No edited line is in the region, but the patch rebinds the test loader: the region's
    ast hash after the patch differs -> needs a human."""
    m, files = _mixed({"train.py": MIXED_TRAIN}, "train.py", MIXED_METRIC)
    text = files["train.py"]
    old = "optimizer = torch.optim.SGD(model.parameters(), lr=0.1)"
    after = text.replace(old, old + "\ntest_loader = train_loader")
    n = text.split("\n").index(old) + 1
    chk = check_file_patch(m, "train.py", text, after, [(n, n)], "llm", files.get, set(files))
    assert chk.verdict == "needs_approval" and chk.reason == "frozen_eval_region"
    assert "its ast" in chk.detail


def test_main_shape_freezes_test_and_helper_module_not_train() -> None:
    m, files = _mixed(dict(MAIN_FILES), "cifar.py", MAIN_METRIC)
    r = m.region("cifar.py")
    assert r is not None and r.functions == ("test",)
    assert [(f.path, f.role) for f in m.frozen] == [("utils/eval.py", "metric_module")]
    assert m.shared_paths() == {"transforms.py", "utils/__init__.py"}
    ok = _check(m, files, "cifar.py", "optimizer.zero_grad()", "optimizer.zero_grad(True)")
    assert ok.verdict == "allowed"
    bad = _check(m, files, "cifar.py",
                 "transform_test = transforms.Compose([transforms.ToTensor()])",
                 "transform_test = transforms.Compose([transforms.RandomErasing()])")  # fmt: skip
    assert bad.verdict == "needs_approval" and bad.reason == "frozen_eval_region"
    helper = check_patch_paths(m, ["utils/eval.py"], "llm")
    assert helper.verdict == "needs_approval" and helper.reason == "frozen_eval_file"
    assert helper.eval_files == ("utils/eval.py",) and "metric_module" in helper.detail


# --- whole-file rule + shared ----------------------------------------------------------------


def _split_manifest() -> FrozenManifest:
    return FrozenManifest(
        frozen=(ManifestFile(path="eval.py", sha256="1" * 64, role="eval_script"),
                ManifestFile(path="metrics.py", sha256="2" * 64, role="metric_module")),
        shared=(ManifestFile(path="data.py", sha256="3" * 64, role="shared"),),
    )  # fmt: skip


def test_whole_file_rule_and_sources() -> None:
    m = _split_manifest()
    for src in ("paper", "repo", "llm", "rule"):  # eval code: a human, whatever the source
        frozen = check_patch_paths(m, ["metrics.py"], src)  # type: ignore[arg-type]
        assert (frozen.verdict, frozen.reason) == ("needs_approval", "frozen_eval_file")
    assert check_patch_paths(m, ["model.py"], "llm").verdict == "allowed"
    llm = check_patch_paths(m, ["data.py"], "llm")
    assert llm.verdict == "needs_approval" and llm.reason == "shared_file_unsourced"
    known_fix = check_patch_paths(m, ["data.py"], "rule")  # a rule fix: the same approval rule
    assert known_fix.verdict == "needs_approval"
    for src in ("paper", "repo"):
        ok = check_patch_paths(m, ["data.py"], src)  # type: ignore[arg-type]
        assert ok.verdict == "allowed" and ok.shared == ("data.py",)


def test_patch_paths_and_shared_touched() -> None:
    diff = "--- a/data.py\n+++ b/data.py\n@@ -1 +1 @@\n-x\n+y\n"
    assert patch_paths(diff) == ("data.py",)
    assert shared_touched(_split_manifest(), [diff, "--- a/model.py\n+++ b/model.py\n"]) == (
        "data.py",
    )


# --- integrity ------------------------------------------------------------------------------


def test_edit_inside_region_after_manifest_is_a_mismatch() -> None:
    m, files = _mixed({"train.py": MIXED_TRAIN}, "train.py", MIXED_METRIC)
    changed, _ = _edit(files["train.py"], "total += labels.size(0)", "total += labels.size(0) + 1")
    got = integrity_mismatches(m, lambda p: None, {"train.py": changed}.get, {"train.py"})
    assert [(x.path, x.kind) for x in got] == [("train.py", "region")]


def test_whitespace_comment_and_code_outside_region_do_not_invalidate() -> None:
    m, files = _mixed({"train.py": MIXED_TRAIN}, "train.py", MIXED_METRIC)
    text = files["train.py"]
    variants = [
        text.replace("import argparse\n", "import argparse  # cli\n\n\n"),  # comment + blank
        text.replace("        loss.backward()", "        # backprop\n\n        loss.backward()"),
        text.replace("lr=0.1)", "lr=0.1, momentum=0.9)"),  # training code, outside the region
        text.replace("        total += labels.size(0)",
                     "        total += labels.size(0)  # a comment in the region"),
    ]  # fmt: skip
    for v in variants:
        assert v != text
        assert integrity_mismatches(m, lambda p: None, {"train.py": v}.get, {"train.py"}) == ()


def test_frozen_file_hash_mismatch() -> None:
    m = _split_manifest()
    got = integrity_mismatches(m, {"eval.py": "1" * 64, "metrics.py": "f" * 64}.get,
                               lambda p: None, set())  # fmt: skip
    assert [(x.path, x.kind, x.actual) for x in got] == [("metrics.py", "file", "f" * 64)]


# --- expected state with approved diffs ----------------------------------------------------

ACC = "correct += (pred == labels).sum().item()"
ACC_NEW = "correct += (pred == labels).sum().item() * 1"


def _region_integrity(files: dict[str, str], m: FrozenManifest, approved: list[str],
                      work: dict[str, str]) -> list[tuple[str, str]]:  # fmt: skip
    expected, errors = expected_manifest(m, approved, files.get, set(files))
    got = (*errors, *integrity_mismatches(expected, lambda p: None, work.get, set(work)))
    return [(x.path, x.kind) for x in got]


def test_approved_region_diff_only_passes() -> None:
    m, files = _mixed({"train.py": MIXED_TRAIN}, "train.py", MIXED_METRIC)
    text = files["train.py"]
    patched, _ = _edit(text, ACC, ACC_NEW)
    diff = unified_diff("train.py", text, patched)
    assert _region_integrity(files, m, [diff], {"train.py": patched}) == []
    # without the approval the same working copy is a mismatch
    assert _region_integrity(files, m, [], {"train.py": patched}) == [("train.py", "region")]
    # and an unapproved patch outside the region on top of it is still fine
    more = patched.replace("lr=0.1)", "lr=0.1, momentum=0.9)")
    assert _region_integrity(files, m, [diff], {"train.py": more}) == []


def test_approved_region_diff_plus_extra_region_edit_is_a_mismatch() -> None:
    m, files = _mixed({"train.py": MIXED_TRAIN}, "train.py", MIXED_METRIC)
    text = files["train.py"]
    patched, _ = _edit(text, ACC, ACC_NEW)
    diff = unified_diff("train.py", text, patched)
    extra, _ = _edit(patched, "total += labels.size(0)", "total += labels.size(0) + 1")
    assert _region_integrity(files, m, [diff], {"train.py": extra}) == [("train.py", "region")]


def test_approved_frozen_file_diff_moves_the_expected_hash() -> None:
    files = {"metrics.py": "def acc(a, b):\n    return a / len(b.items)\n"}
    m = FrozenManifest(frozen=(ManifestFile(path="metrics.py", sha256=_sha(files["metrics.py"]),
                                            role="metric_module"),))  # fmt: skip
    after = files["metrics.py"].replace("b.items", "b")
    diff = unified_diff("metrics.py", files["metrics.py"], after)
    expected, errors = expected_manifest(m, [diff], files.get, set(files))
    assert errors == () and expected.frozen[0].sha256 == _sha(after)
    assert integrity_mismatches(expected, {"metrics.py": _sha(after)}.get, files.get,
                                set(files)) == ()  # fmt: skip
    other = after.replace("a /", "a * 2 /")  # approved diff + one more change: mismatch
    got = integrity_mismatches(expected, {"metrics.py": _sha(other)}.get, files.get, set(files))
    assert [(x.path, x.kind) for x in got] == [("metrics.py", "file")]


def test_approved_diff_that_does_not_apply_fails_closed() -> None:
    files = {"metrics.py": "x = 1\n"}
    m = FrozenManifest(frozen=(ManifestFile(path="metrics.py", sha256=_sha("x = 1\n"),
                                            role="metric_module"),))  # fmt: skip
    stale = unified_diff("metrics.py", "y = 1\n", "y = 2\n")
    _, errors = expected_manifest(m, [stale], files.get, set(files))
    assert [(x.path, x.kind, x.actual) for x in errors] == [("metrics.py", "file", None)]


def test_region_patch_that_cannot_be_verified_is_rejected() -> None:
    """A patch after which the region cannot be located (here test() starts training, so
    it is no longer an eval function) is rejected in code: nothing could verify it."""
    m, files = _mixed({"train.py": MIXED_TRAIN}, "train.py", MIXED_METRIC)
    after, edited = _edit(files["train.py"], "    model.train()", "    optimizer.step()")
    chk = check_file_patch(m, "train.py", files["train.py"], after, edited, "llm", files.get,
                           set(files))  # fmt: skip
    assert chk.rejected and chk.reason == "region_unverifiable"
    assert "not located after" in chk.detail


def test_unlocatable_region_is_reported_not_guessed() -> None:
    text = "import sys\nfrom helper import compute\n\nprint('acc: %.2f' % (compute(sys.argv)))\n"
    reason = locate_region("t.py", text, ["print('acc: %.2f' % (compute(sys.argv)))"],
                           {}.get, {"t.py"})  # fmt: skip
    assert isinstance(reason, str)
    b = build_manifest(train_scripts=["t.py"], eval_scripts=[],
                       metric_outputs=[("t.py", "print('missing line')")], repo_files={"t.py"},
                       read={"t.py": text}.get, sha=lambda p: "9" * 64)  # fmt: skip
    assert "metric line not found" in b.unlocated["t.py"]
    assert [(f.path, f.role) for f in b.manifest.frozen] == [("t.py", "unlocated_region")]


# --- the 4 eval repos ------------------------------------------------------------------------

EVAL_REPOS = {
    "toy_critic": (ROOT / "evals" / "toy_critic" / "toyrepo",
                   {"train.py": ['print("test_acc: %.3f" % (test_acc), flush=True)  # noqa: UP031 '
                                 "(printf metric line)"]}),
    "toy_reflexion": (ROOT / "evals" / "toy_reflexion" / "toyrepo",
                      {"train.py": ['print("test_err: %.2f" % (test_err), flush=True)  # noqa: '
                                    "UP031 (printf metric line, like many repos)"]}),
    "cutout": (ROOT / "runs" / "cutout" / "repo",
               {"train.py": ["tqdm.write('test_acc: %.3f' % (test_acc))"]}),
    "random_erasing": (ROOT / "runs" / "random_erasing" / "repo",
                       {p: ["print(' Test Loss:  %.8f, Test Acc:  %.2f' % (test_loss, test_acc))"]
                        for p in ("cifar.py", "fashionmnist.py")}),
}  # fmt: skip


@pytest.mark.parametrize("name", list(EVAL_REPOS))
def test_region_located_in_eval_repos(name: str) -> None:
    """cutout / random_erasing clones live under runs/ (not in git): skipped when absent;
    the cutout / random_erasing shapes above always run."""
    root, outputs = EVAL_REPOS[name]
    if not root.is_dir():
        pytest.skip(f"{root} not cloned")
    files = {p.relative_to(root).as_posix(): p for p in root.rglob("*")
             if p.is_file() and ".git" not in p.parts}  # fmt: skip

    def read(p: str) -> str | None:
        return files[p].read_text(errors="replace") if p in files else None

    b = build_manifest(
        train_scripts=list(outputs), eval_scripts=[],
        metric_outputs=[(p, q) for p, qs in outputs.items() for q in qs],
        repo_files=set(files), read=read,
        sha=lambda p: hashlib.sha256(files[p].read_bytes()).hexdigest() if p in files else None,
    )  # fmt: skip
    assert dict(b.unlocated) == {}
    m = b.manifest
    assert {r.path for r in m.regions} == set(outputs)
    print(f"\n[{name}] frozen={[(f.path, f.role) for f in m.frozen]} "
          f"shared={sorted(m.shared_paths())}")  # fmt: skip
    for r in m.regions:
        print(f"[{name}] region {r.path}: functions={list(r.functions)} ranges={list(r.ranges)}")


def test_multi_line_helper_call_seed_is_located_as_the_scanner_cites_it() -> None:
    """mixup's shape: the metric is printed by a repo helper called over several lines; the
    scanner cites the call joined into one line, the locator finds it the same way."""
    text = (
        "from utils import progress_bar\n\n\n"
        "def test(loader, model):\n"
        "    correct = 0\n    total = 0\n"
        "    for batch_idx, (x, y) in enumerate(loader):\n"
        "        correct += (model(x).argmax(1) == y).sum().item()\n"
        "        total += y.size(0)\n"
        "        progress_bar(batch_idx, len(loader),\n"
        "                     'Acc: %.3f%%'\n"
        "                     % (100.*correct/total))\n"
    )
    helper = "import sys\n\n\ndef progress_bar(i, n, msg):\n    sys.stdout.write(msg)\n"
    files = {"train.py": text, "utils.py": helper}
    seed = "progress_bar(batch_idx, len(loader), 'Acc: %.3f%%' % (100.*correct/total))"
    r = locate_region("train.py", text, [seed], files.get, set(files))
    assert not isinstance(r, str), r
    assert r.functions == ("test",)


def test_claim_seed_reads_record_the_placeholder_the_claim_reads() -> None:
    from reproducer.domain.run_plan import parse_metric_line
    from reproducer.rules.frozen import claim_seed_reads

    line = "print('Loss: %.3f | Acc: %.3f%% (%d/%d)' % (l, a, c, t))"
    results = [
        {"path": "t.py", "line_no": 9, "line": line},
        {"path": "t.py", "line_no": 12, "line": "print('Best acc:')\nprint(best)"},
    ]
    acc = parse_metric_line(line, 1).pattern
    ((path, n, sr),) = claim_seed_reads(results, acc)
    assert (path, n, sr.text, sr.holes, sr.indices) == ("t.py", 9, line, 4, (1,))
    best = parse_metric_line("print('Best acc:')\nprint(best)").pattern
    ((_, _, two),) = claim_seed_reads(results, best)
    assert (two.text, two.holes, two.indices) == ("print(best)", 1, (0,))


def test_read_fallbacks_when_placeholders_and_values_disagree() -> None:
    from reproducer.rules.frozen import SeedRead, read_fallbacks

    text = "def f(l, a):\n    print('L: %.3f | A: %.3f' % (l, a))\n    print('A: %.3f' % a)\n"
    ok = SeedRead(text="print('A: %.3f' % a)", holes=1, indices=(0,))
    off = SeedRead(text="print('L: %.3f | A: %.3f' % (l, a))", holes=3, indices=(1,))
    assert read_fallbacks(text, {ok.text: ok}) == ()
    (why,) = read_fallbacks(text, {off.text: off})
    assert why.startswith("line 2: 3 placeholder(s) but 2 formatted value(s)")
    out = SeedRead(text=off.text, holes=2, indices=(5,))
    assert "not among the 2 value(s)" in read_fallbacks(text, {out.text: out})[0]


SIDE = """import torch
from tools import bump, check, note, show


def test(loader, model, criterion):
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        out = model(x)
        step_loss = criterion(out, y)
        test_loss += step_loss
        correct += (out.argmax(1) == y).sum()
        total += y.size(0)
        bump(correct)
        alias = total
        show(alias)
        note(test_loss)
        if check(correct):
            continue
        print('Loss: %.3f | Acc: %.3f' % (test_loss, 100.0 * correct / total))
    return correct
"""
SIDE_SEED = "print('Loss: %.3f | Acc: %.3f' % (test_loss, 100.0 * correct / total))"


def _side(text: str = SIDE):  # type: ignore[no-untyped-def]
    from reproducer.rules.frozen import SeedRead, locate_region

    sr = SeedRead(text=SIDE_SEED, holes=2, indices=(1,))
    r = locate_region("t.py", text, [SIDE_SEED], lambda p: None, {"t.py"}, {SIDE_SEED: sr})
    assert not isinstance(r, str), r
    return r


def _n(needle: str) -> int:
    return next(i for i, ln in enumerate(SIDE.splitlines(), 1) if needle in ln)


def _frozen_lines(r) -> set[int]:  # type: ignore[no-untyped-def]
    return {n for a, z in r.ranges for n in range(a, z + 1)}


def test_calls_on_read_values_and_their_aliases_are_in_the_slice() -> None:
    r = _side()
    frozen = _frozen_lines(r)
    for needle in ("bump(correct)", "alias = total", "show(alias)", "if check(correct)",
                   "step_loss = criterion(out, y)", "correct += ", "total += "):  # fmt: skip
        assert _n(needle) in frozen, needle
    # a call on an unrelated name in the same loop (logging test_loss) is not frozen
    for needle in ("note(test_loss)", "test_loss += step_loss", "test_loss = 0.0"):
        assert _n(needle) not in frozen, needle


@pytest.mark.parametrize(("old", "new", "flagged"), [
    ("bump(correct)", "bump(correct, 2)", True),  # f(correct) inside the eval loop
    ("show(alias)", "show(alias, reset=True)", True),  # y = correct; g(y)
    ("alias = total", "alias = correct", True),
    ("note(test_loss)", "note(test_loss, flush=True)", False),
])  # fmt: skip
def test_an_edit_to_a_call_on_a_read_value_is_flagged(old: str, new: str, flagged: bool) -> None:
    before = _side()
    after = _side(SIDE.replace(old, new, 1))
    changed = after.ast_sha256 != before.ast_sha256 or _n(old) in _frozen_lines(before)
    assert changed is flagged


def test_a_new_call_on_a_read_value_changes_the_region() -> None:
    """Inserted next to an unfrozen line: only the hash (the region located again) sees it."""
    before = _side()
    after = _side(SIDE.replace("        note(test_loss)\n",
                               "        note(test_loss)\n        correct.zero_()\n"))  # fmt: skip
    assert after.ast_sha256 != before.ast_sha256
    imported = _side(
        SIDE.replace(
            "        note(test_loss)\n", "        note(test_loss)\n        torch.manual_seed(0)\n"
        )
    )
    assert imported.ast_sha256 == before.ast_sha256  # a call on an imported module


# random_erasing shape (rules-only baseline): no plan regex yet; subtask C cites the metric
# scanner's lines as they are, including the label half of a two-line metric
RE_CIFAR = """import argparse

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=2)
args = parser.parse_args()

best_acc = 0  # best test accuracy


def main():
    global best_acc
    testloader = torch.utils.data.DataLoader(torch.zeros(4), batch_size=2)
    trainloader = torch.utils.data.DataLoader(torch.zeros(4), batch_size=2)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for epoch in range(args.epochs):
        train_loss = train(trainloader, model, optimizer)
        test_loss, test_acc = test(testloader, model)
        print(' Test Loss:  %.8f, Test Acc:  %.2f' % (test_loss, test_acc))
        best_acc = max(test_acc, best_acc)
    print('Best acc:')
    print(best_acc)


def train(trainloader, model, optimizer):
    for inputs, targets in trainloader:
        inputs, targets = inputs.cuda(), targets.cuda(async=True)
        loss = model(inputs).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def test(testloader, model):
    correct = 0
    for inputs, targets in testloader:
        correct += (model(inputs).argmax(1) == targets).sum().item()
    return 0.0, 100.0 * correct / len(testloader.dataset)


if __name__ == '__main__':
    main()
"""
RE_LABEL_LINE = RE_CIFAR.splitlines().index("    print('Best acc:')") + 1
RE_SCANNER = ("print(' Test Loss:  %.8f, Test Acc:  %.2f' % (test_loss, test_acc))",
              "print('Best acc:')", "print(best_acc)")  # fmt: skip


def test_scanner_seeds_with_a_two_line_metric_locate_the_region_and_allow_the_async_fix() -> None:
    from reproducer.rules.frozen import seed_value_lines

    files = {"cifar.py": RE_CIFAR}
    # the label line alone prints no value: the locator cannot seed from it
    label_only = locate_region("cifar.py", RE_CIFAR, list(RE_SCANNER), files.get, set(files))
    assert label_only == f"line {RE_LABEL_LINE}: the printed value cannot be read"
    # ... so it seeds its value line, as claim_seed_reads does with a plan pattern
    assert seed_value_lines(RE_CIFAR, RE_SCANNER) == [RE_SCANNER[0], "print(best_acc)"]
    assert seed_value_lines(RE_CIFAR, ["print('Best acc:')\nprint(best_acc)"]) == [
        "print(best_acc)"]  # fmt: skip
    built = build_manifest(train_scripts=["cifar.py"], eval_scripts=[],
                           metric_outputs=[("cifar.py", q) for q in RE_SCANNER],
                           repo_files=set(files), read=files.get,
                           sha=lambda p: _sha(files[p]) if p in files else None)  # fmt: skip
    assert built.unlocated == {} and built.manifest.frozen_paths() == frozenset()
    (region,) = built.manifest.regions
    assert region.seed_lines == (RE_SCANNER[0], "print(best_acc)")
    assert "test" in region.functions
    # the async= line is training code: the rule patch is allowed, no human needed
    n = (
        RE_CIFAR.splitlines().index(
            "        inputs, targets = inputs.cuda(), targets.cuda(async=True)"
        )
        + 1
    )
    assert not any(a <= n <= z for a, z in region.ranges)
    after = RE_CIFAR.replace("async=True", "non_blocking=True")
    chk = check_file_patch(built.manifest, "cifar.py", RE_CIFAR, after, [(n, n)], "rule",
                           files.get, set(files))  # fmt: skip
    assert chk.verdict == "allowed", chk.detail


def test_a_label_without_its_value_line_still_freezes_the_whole_file() -> None:
    """Not weakened: a label-only seed with no bare value print after it stays unlocated."""
    text = RE_CIFAR.replace("    print(best_acc)\n", "    print(best_acc, 'done')\n")
    files = {"cifar.py": text}
    built = build_manifest(train_scripts=["cifar.py"], eval_scripts=[],
                           metric_outputs=[("cifar.py", q) for q in RE_SCANNER[:2]],
                           repo_files=set(files), read=files.get,
                           sha=lambda p: _sha(files[p]) if p in files else None)  # fmt: skip
    assert built.unlocated == {
        "cifar.py": f"line {RE_LABEL_LINE}: the printed value cannot be read"}  # fmt: skip
    assert built.manifest.unlocated() == ("cifar.py",)
