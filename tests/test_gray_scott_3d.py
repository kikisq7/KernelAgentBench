"""The 3D study, and the cases that have to stay true before any trial starts."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kernel_agent_bench.schemas import EvaluationConfig, EvaluationResult

_PYTHON_DUMP = r"""
import sys
from pathlib import Path
sys.path.insert(0, "python")
from numba import set_num_threads
set_num_threads(4)
from gray_scott_3d.notebook import GrayScottParams, initialize_fields
from gray_scott_3d.cpu.baseline import prepare_baseline, run_baseline
directory = Path(sys.argv[1])
params = GrayScottParams()
shapes = [(17, 19, 23), (31, 29, 27), (32, 16, 24), (18, 20, 21)]
hots = [(16, 16, 16, 8, 8, 8), (16, 17, 18, 4, 5, 6), (16, 16, 16, 1, 1, 1), (16, 17, 18, 14, 15, 16)]

def write(name, u, v):
    (directory / name).write_bytes(u.tobytes() + v.tobytes())

for nx, ny, nz in shapes:
    for steps in (0, 1, 5, 7, 50):
        u, v = initialize_fields(nx, ny, nz)
        state = run_baseline(prepare_baseline(u, v), params, steps)
        write(f"noise-{nx}x{ny}x{nz}-s{steps}.bin", state.U, state.V)
for nx, ny, nz, x, y, z in hots:
    for both in (False, True):
        import numpy as np
        u = np.zeros((nz, ny, nx))
        v = np.zeros((nz, ny, nx))
        u[z, y, x] = 1.0
        if both:
            v[z, y, x] = 1.0
        state = run_baseline(prepare_baseline(u, v), params, 1)
        kind = "hot-uv" if both else "hot-u"
        write(f"{kind}-{nx}x{ny}x{nz}-{x}-{y}-{z}.bin", state.U, state.V)
"""

PROJECT = Path(__file__).resolve().parents[1]
PYTHON = PROJECT / ".venv" / "bin" / "python"
if not PYTHON.is_file():
    PYTHON = Path(sys.executable)


def _run(command: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=PROJECT, text=True, capture_output=True, timeout=timeout, check=False)


def test_three_d_study_covers_every_track() -> None:
    from kernel_agent_bench.config import load_study

    study = load_study(PROJECT / "config" / "study-3d.yaml")
    assert study.study_id == "gray-scott-3d-v1"
    assert [language.id for language in study.languages] == [
        "julia-cpu", "julia-cuda", "julia-ka", "cpp-cpu", "cpp",
        "python-cpu", "python-triton", "rust-cpu", "rust-gpu",
    ]
    assert {language.kernel_family for language in study.languages} == {"gray_scott_3d"}
    assert study.evaluation.correctness_steps == [1, 5, 7, 50]
    assert study.evaluation.correctness_dtypes == ["Float32", "Float64"]
    assert 7 % 2 and 7 % 4 and 7 % 8
    assert study.evaluation.performance_shapes == [(128, 128, 128), (256, 256, 256), (512, 512, 512)]
    for language in study.languages:
        for path in (*language.editable_paths, *language.workspace_paths, language.prompt_path):
            assert (PROJECT / path).exists(), path
        evaluation = language.evaluation or study.evaluation
        assert evaluation.correctness_shapes == [
            (17, 19, 23), (31, 29, 27), (32, 16, 24), (18, 20, 21)
        ]
        assert evaluation.correctness_steps == [1, 5, 7, 50]
        assert evaluation.correctness_dtypes == ["Float32", "Float64"]
        if language.backend == "cpu":
            assert language.evaluate_locally and not language.requires_gpu
            assert evaluation.cpu_threads == 4
            assert evaluation.performance_shapes == [(64, 64, 64), (96, 96, 96), (128, 128, 128)]
            assert evaluation.steps == 200
        else:
            assert language.requires_gpu and not language.evaluate_locally


def test_qr_study_is_in_the_agent_loop() -> None:
    from kernel_agent_bench.config import load_study
    from kernel_agent_bench.orcd import julia_qr_command

    study = load_study(PROJECT / "config" / "study-qr.yaml")
    assert study.study_id == "householder-qr-v2"
    assert [language.id for language in study.languages] == [
        "julia-cpu", "cpp-cpu", "python-cpu",
        "julia-ka", "julia-cuda", "cpp", "python-triton",
    ]
    assert {language.kernel_family for language in study.languages} == {"householder_qr"}
    assert study.evaluation.correctness_dtypes == ["Float32", "Float64"]
    assert study.replicates == 1
    for language in study.languages:
        for path in (*language.editable_paths, *language.workspace_paths, language.prompt_path):
            assert (PROJECT / path).exists(), path
        evaluation = language.evaluation or study.evaluation
        assert evaluation.correctness_dtypes == ["Float32", "Float64"]
        assert evaluation.atol == 1e-10 and evaluation.rtol == 1e-8
    cpu_languages = [language for language in study.languages if language.backend == "cpu"]
    assert [language.id for language in cpu_languages] == ["julia-cpu", "cpp-cpu", "python-cpu"]
    for cpu in cpu_languages:
        assert cpu.evaluate_locally and cpu.evaluation is not None
        assert cpu.evaluation.cpu_threads == 4
        assert cpu.evaluation.performance_shapes == [(256, 256), (512, 512), (1024, 1024)]
    for gpu in study.languages:
        if gpu.backend == "cpu":
            continue
        assert gpu.requires_gpu and not gpu.evaluate_locally
        assert gpu.evaluation is None
    assert julia_qr_command(PROJECT, 4)[-1].endswith("evaluate_qr.jl")


def test_qr_gpu_languages_render_their_own_evaluators(tmp_path: Path) -> None:
    from kernel_agent_bench.orcd import _remote_qr_command, manifest_evaluator_args
    from kernel_agent_bench.schemas import CandidateManifest

    study_evaluation = EvaluationConfig.model_validate({
        "dtype": "Float64",
        "correctness_shapes": [[1, 1], [17, 13]],
        "correctness_steps": [1],
        "correctness_dtypes": ["Float32", "Float64"],
        "performance_shapes": [[256, 256]],
        "steps": 1,
        "warmups": 1,
        "repetitions": 3,
        "atol": 1e-10,
        "rtol": 1e-8,
        "max_regression_fraction": 0.03,
        "min_relative_improvement": 0.05,
    })
    expected = {
        "julia-ka": ("julia/evaluate_qr.jl", ["--backend", "ka", "--device", "cuda"]),
        "julia-cuda": ("julia/evaluate_qr.jl", ["--backend", "cuda", "--device", "cuda"]),
        "python-triton": ("python/evaluate_qr.py", ["--backend", "triton"]),
        "cpp": ("evaluate_opencl_qr", ["--compile-seconds"]),
    }
    for language, (script, flags) in expected.items():
        manifest = CandidateManifest(
            candidate_id=f"qr-{language}", trial_id="t", baseline_commit="0" * 40, patch_sha256="0" * 64,
            patch_file="patch.diff", iteration=1, language=language, task_version="householder-qr-v2",
            study_hash="0" * 64, prompt_sha256="0" * 64, kernel_family="householder_qr",
            evaluation=study_evaluation,
        )
        args = manifest_evaluator_args(manifest, tmp_path / "result.json")
        command = _remote_qr_command(manifest, "KernelAgentBench", args)
        assert script in command, language
        for flag in flags:
            assert flag in command, (language, flag)
        assert "evaluate_3d" not in command and "evaluate_candidate" not in command


def test_qr_result_may_carry_factor_readback_times() -> None:
    row = {
        "shape": [4, 4], "baseline_samples_ms": [1.0], "candidate_samples_ms": [1.0],
        "baseline_median_ms": 1.0, "candidate_median_ms": 1.0, "speedup": 1.0, "correct": True,
        "max_abs_error": 0.0, "relative_l2_error": 0.0, "timer": "cuda_event",
        "baseline_factors_ms": 0.1, "candidate_factors_ms": 0.1,
    }
    result = EvaluationResult.model_validate({
        "candidate_id": "x", "language": "julia-cpu", "evaluator_version": "v", "status": "passed",
        "correct": True, "workloads": [row],
    })
    assert result.workloads[0].candidate_factors_ms == 0.1


def test_two_d_study_is_unchanged() -> None:
    from kernel_agent_bench.config import load_study

    study = load_study(PROJECT / "config" / "study.example.yaml")
    assert {language.kernel_family for language in study.languages} == {"gray_scott"}
    assert [language.id for language in study.languages] == [
        "julia-cpu", "cpp-cpu", "python-cpu",
        "julia-cuda", "julia-ka", "cpp", "python-triton",
    ]
    assert study.evaluation.correctness_steps == [1, 5, 50]
    assert study.evaluation.correctness_dtypes == ["Float64"]
    assert study.evaluation.performance_shapes[0] == (1024, 1024)


def test_shapes_are_two_or_three_positive_ints() -> None:
    from kernel_agent_bench.config import load_study

    base = load_study(PROJECT / "config" / "study-3d.yaml").evaluation.model_dump()
    accepted = EvaluationConfig.model_validate(base | {"performance_shapes": [[8, 9, 10]]})
    assert accepted.performance_shapes == [(8, 9, 10)]
    with pytest.raises(ValueError):
        EvaluationConfig.model_validate(base | {"performance_shapes": [[8, 9, 10, 11]]})
    with pytest.raises(ValueError):
        EvaluationConfig.model_validate(base | {"performance_shapes": [[0, 16, 16]]})


def test_python_cpu_matches_the_closed_form() -> None:
    completed = _run([str(PYTHON), "python/tests/run_tests_3d.py", "cpu"], timeout=180)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_julia_cpu_and_ka_match_the_closed_form() -> None:
    for backend in ("cpu", "ka"):
        completed = _run(
            ["julia", "--threads=4", "--project=julia", "julia/test/runtests_3d.jl", backend],
            timeout=300,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr


def test_cpp_cpu_matches_the_closed_form() -> None:
    completed = _run(["bash", "cpp/test/run_cpu_tests_3d.sh"], timeout=120)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_opencl_matches_or_skips_without_fp64(tmp_path: Path) -> None:
    completed = _run(["bash", "cpp/test/run_opencl_tests_3d.sh"], timeout=120)
    text = completed.stdout + completed.stderr
    assert completed.returncode == 0, text
    assert "passed" in text or "skip" in text


def test_evaluator_smoke_uses_the_awkward_step(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    completed = _run(
        [
            str(PYTHON), "python/evaluate_3d.py", "--backend", "cpu", "--candidate-id", "smoke",
            "--language", "python-cpu", "--output", str(output), "--shapes", "16x16x16",
            "--correctness-shapes", "17x19x23", "--correctness-steps", "1,7",
            "--steps", "2", "--warmups", "0", "--repetitions", "1", "--threads", "4",
        ],
        timeout=180,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = EvaluationResult.model_validate_json(output.read_text())
    assert result.correct and result.status == "passed"
    assert [(case["dtype"], case["steps"]) for case in result.correctness_cases] == [
        ("Float32", 1), ("Float32", 7), ("Float64", 1), ("Float64", 7),
    ]
    assert tuple(result.correctness_cases[0]["shape"]) == (17, 19, 23)
    assert result.geometric_mean_speedup is not None and result.geometric_mean_speedup > 0


def test_cpu_languages_dump_the_same_bytes(tmp_path: Path) -> None:
    """A y/z stride swap passes a cubic hot cell. The noise field does not."""
    julia_dir = tmp_path / "julia"
    cpp_dir = tmp_path / "cpp"
    python_dir = tmp_path / "python"
    julia_dir.mkdir()
    cpp_dir.mkdir()
    python_dir.mkdir()
    julia = _run(["julia", "--threads=4", "--project=julia", "julia/test/dump_3d.jl", str(julia_dir)], timeout=180)
    assert julia.returncode == 0, julia.stdout + julia.stderr
    binary = PROJECT / ".build" / "gs3d" / "cpu_correctness_3d"
    if not binary.is_file():
        built = _run(["bash", "cpp/test/run_cpu_tests_3d.sh"], timeout=120)
        assert built.returncode == 0, built.stdout + built.stderr
    cpp = _run([str(binary), str(cpp_dir)], timeout=180)
    assert cpp.returncode == 0, cpp.stdout + cpp.stderr
    names = sorted(path.name for path in julia_dir.iterdir())
    assert names == sorted(path.name for path in cpp_dir.iterdir())
    assert any(name.startswith("noise-17x19x23") for name in names)
    assert any(name.startswith("hot-uv-16x17x18-4-5-6") for name in names)
    for name in names:
        assert (julia_dir / name).read_bytes() == (cpp_dir / name).read_bytes(), name
    python = _run(
        [str(PYTHON), "-c", _PYTHON_DUMP, str(python_dir)],
        timeout=180,
    )
    assert python.returncode == 0, python.stdout + python.stderr
    for name in names:
        assert (julia_dir / name).read_bytes() == (python_dir / name).read_bytes(), name
    if shutil.which("cargo"):
        rust_dir = tmp_path / "rust"
        rust = _run(
            [
                "cargo", "run", "--quiet", "--release",
                "--manifest-path", "rust/gray_scott_3d/Cargo.toml", "--", "dump", str(rust_dir),
            ],
            timeout=600,
        )
        assert rust.returncode == 0, rust.stdout + rust.stderr
        for name in names:
            assert (julia_dir / name).read_bytes() == (rust_dir / name).read_bytes(), name


@pytest.mark.skipif(shutil.which("cargo") is None, reason="Rust is not installed")
def test_rust_cpu_and_cubecl_cpu_match_the_closed_form() -> None:
    cpu = _run(
        ["cargo", "test", "--manifest-path", "rust/gray_scott_3d/Cargo.toml", "--test", "correctness"],
        timeout=600,
    )
    assert cpu.returncode == 0, cpu.stdout + cpu.stderr
    gpu = _run(
        [
            "cargo", "test", "--manifest-path", "rust/gray_scott_3d/Cargo.toml",
            "--features", "cpu", "--test", "correctness", "cubecl",
        ],
        timeout=600,
    )
    assert gpu.returncode == 0, gpu.stdout + gpu.stderr


def test_remote_commands_use_the_3d_evaluators() -> None:
    from kernel_agent_bench.config import load_study
    from kernel_agent_bench.orcd import _remote_3d_command, julia_3d_command, julia_command
    from kernel_agent_bench.schemas import CandidateManifest

    evaluation = load_study(PROJECT / "config" / "study-3d.yaml").evaluation

    def manifest(language: str) -> CandidateManifest:
        return CandidateManifest(
            candidate_id="c1",
            trial_id="t1",
            baseline_commit="abc",
            patch_sha256="0" * 64,
            patch_file="candidate.patch",
            iteration=1,
            language=language,
            task_version="gray-scott-3d-v1",
            study_hash="h",
            prompt_sha256="p",
            kernel_family="gray_scott_3d",
            evaluation=evaluation,
        )

    julia = _remote_3d_command(manifest("julia-cuda"), "KernelAgentBench", ["--backend", "cuda"])
    assert "evaluate_3d.jl" in julia and "evaluate_candidate.jl" not in julia
    triton = _remote_3d_command(manifest("python-triton"), "KernelAgentBench", [])
    assert "evaluate_3d.py" in triton and "evaluate_candidate.py" not in triton
    cpp = _remote_3d_command(manifest("cpp"), "KernelAgentBench", [])
    assert "evaluate_opencl_3d.cpp" in cpp and "-ffp-contract=off" in cpp
    assert cpp.index("json_finite") < cpp.index("g++")
    assert "refusing to compile: score.hpp still streams bare inf" in cpp
    rust = _remote_3d_command(manifest("rust-gpu"), "KernelAgentBench", ["--language", "rust-gpu"])
    assert "--features cuda" in rust and " eval " in rust
    local = julia_3d_command(PROJECT, 4)
    assert local[1] == "--threads=4" and local[-1].endswith("evaluate_3d.jl")
    assert julia_command(PROJECT, 4)[-1].endswith("evaluate_candidate.jl")
