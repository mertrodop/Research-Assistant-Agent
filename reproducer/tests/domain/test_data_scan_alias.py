"""Dataset classes called through a simple name alias (Random Erasing's cifar.py shape)."""

from __future__ import annotations

from pathlib import Path

from reproducer.domain.data_plan import plan_data_mounts, select_datasets
from reproducer.domain.data_scan import (
    DatasetCallScan,
    dataset_calls_evidence,
    find_dataset_calls,
    load_dataset_calls,
)
from reproducer.graph.nodes.data import scan_dataset_calls
from reproducer.providers.store import RunStore

# the shape of zhunzhong07/Random-Erasing cifar.py (inside main(), if/else alias)
CIFAR = """import torchvision.datasets as datasets
import torch.utils.data as data

def main():
    if args.dataset == 'cifar10':
        dataloader = datasets.CIFAR10
        num_classes = 10
    else:
        dataloader = datasets.CIFAR100
        num_classes = 100

    trainset = dataloader(root='./data', train=True, download=True, transform=transform_train)
    trainloader = data.DataLoader(trainset, batch_size=128, shuffle=True)

    testset = dataloader(root='./data', train=False, download=False, transform=transform_test)
"""
SRC = "repo:o/r@x"


def _calls(text: str) -> list[tuple[int, str, str | None, bool | None]]:
    return [(c.line, c.cls, c.root, c.download) for c in find_dataset_calls({"f.py": text}).calls]


def test_if_else_alias_gives_one_call_per_class() -> None:
    assert _calls(CIFAR) == [
        (12, "CIFAR10", "./data", True),
        (12, "CIFAR100", "./data", True),
        (15, "CIFAR10", "./data", False),
        (15, "CIFAR100", "./data", False),
    ]


def test_both_spec_datasets_are_selected_and_mounted() -> None:
    calls = find_dataset_calls({"cifar.py": CIFAR}).calls
    sel = select_datasets(["cifar10", "cifar100"], calls)
    assert sel.selected == ("cifar10", "cifar100")
    assert not [w for w in sel.warnings if "not found by the scan" in w]
    (mount,) = plan_data_mounts(calls, sel.selected, "/host/cache").mounts
    assert (mount.host, mount.container) == ("/host/cache", "/work/data")
    assert mount.calls == (
        "cifar.py:12 CIFAR10",
        "cifar.py:12 CIFAR100",
        "cifar.py:15 CIFAR10",
        "cifar.py:15 CIFAR100",
    )


def test_alias_chains_and_from_imports() -> None:
    text = (
        "from torchvision.datasets import MNIST\n"
        "base = MNIST\n"
        "ds = base\n"
        "x = ds('/data/mnist', download=True)\n"
    )
    assert _calls(text) == [(4, "MNIST", "/data/mnist", True)]


def test_ambiguous_names_are_not_followed() -> None:
    head = "import torchvision.datasets as datasets\nimport torch\n"
    other_value = head + "f = datasets.CIFAR10\nf = torch.utils.data.DataLoader\nf('./d')\n"
    parameter = head + "g = datasets.CIFAR10\ndef run(g):\n    g('./d')\n"
    loop = head + "for h in (datasets.CIFAR10,):\n    h('./d')\n"
    tuple_target = head + "a, b = datasets.CIFAR10, datasets.MNIST\na('./d')\n"
    augmented = head + "k = datasets.CIFAR10\nk += 1\nk('./d')\n"
    for text in (other_value, parameter, loop, tuple_target, augmented):
        assert _calls(text) == [], text


def test_direct_calls_are_unchanged() -> None:
    text = "import torchvision\nx = torchvision.datasets.CIFAR10(root='./data', download=True)\n"
    assert _calls(text) == [(2, "CIFAR10", "./data", True)]


def test_newest_stored_record_per_path_wins() -> None:
    old = dataset_calls_evidence(DatasetCallScan(scanned=("cifar.py",)), SRC, {})
    new = dataset_calls_evidence(find_dataset_calls({"cifar.py": CIFAR}), SRC, {})
    evidence = {e.evidence_id: e for e in (*old, *new)}
    scan = load_dataset_calls(evidence, SRC)
    assert scan is not None and {c.cls for c in scan.calls} == {"CIFAR10", "CIFAR100"}
    reverse = {e.evidence_id: e for e in (*new, *old)}
    assert load_dataset_calls(reverse, SRC).calls == ()  # type: ignore[union-attr]


def test_stale_stored_scan_is_replaced_by_a_clone_rescan(tmp_path: Path) -> None:
    out = tmp_path / "run"
    (out / "repo").mkdir(parents=True)
    (out / "repo" / "cifar.py").write_text(CIFAR)
    store = RunStore(out)
    for ev in dataset_calls_evidence(DatasetCallScan(scanned=("cifar.py",)), SRC, {}):
        store.append_evidence(ev)  # what the old scanner stored: no calls
    scan, origin = scan_dataset_calls(out, store, SRC, store.load_evidence())
    assert origin == "clone" and {c.cls for c in scan.calls} == {"CIFAR10", "CIFAR100"}
    stored = load_dataset_calls(store.load_evidence(), SRC)
    assert stored is not None and stored.calls == scan.calls  # later readers see the fix
    n = len((out / "evidence.jsonl").read_text().splitlines())
    scan_dataset_calls(out, store, SRC, store.load_evidence())  # same result: nothing new
    assert len((out / "evidence.jsonl").read_text().splitlines()) == n


def test_without_a_clone_the_stored_scan_is_used(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    for ev in dataset_calls_evidence(find_dataset_calls({"cifar.py": CIFAR}), SRC, {}):
        store.append_evidence(ev)
    scan, origin = scan_dataset_calls(tmp_path, store, SRC, store.load_evidence())
    assert origin == "stored evidence" and len(scan.calls) == 4
