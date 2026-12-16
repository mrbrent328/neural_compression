"""E62 unit checks: teacher matrix extraction + student shell loading."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E62"))
import torch  # noqa: E402

import e62_distill as E62  # noqa: E402

TEACHER = Path(__file__).resolve().parent.parent / "runs/pslm_dense_eq_long30_s1337/dense_research_small_seed1337/best.pt"


@unittest.skipUnless(TEACHER.exists(), "teacher checkpoint not present locally")
class E62Tests(unittest.TestCase):
    def test_teacher_matrices_and_student_shell(self):
        ckpt = torch.load(TEACHER, map_location="cpu", weights_only=False)
        sd = ckpt["model"]
        mats = E62.teacher_matrices(sd)
        self.assertEqual(len(mats), 24)
        self.assertEqual(sum(m["W"].numel() for m in mats), 8 * 3 * 384 * 800)
        student = E62.build_student(sd, rank=64, seed=6201)
        # shell weights copied from teacher
        self.assertTrue(torch.equal(student.embed.weight, sd["embed.weight"]))

    def test_svd_reconstruct_shapes(self):
        W = torch.randn(50, 30)
        approx = E62.svd_reconstruct(W, rank=5)
        self.assertEqual(tuple(approx.shape), (50, 30))
        err = float((approx - W).pow(2).mean().sqrt() / W.pow(2).mean().sqrt())
        zero_err = 1.0
        self.assertLess(err, zero_err)


if __name__ == "__main__":
    unittest.main()
