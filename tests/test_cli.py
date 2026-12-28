"""Standard-library end-to-end tests exercise the compiled C++ executable."""
import json
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN = ROOT / "build/tensorforge"

class Cli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(dir=ROOT / "build")
        cls.path = pathlib.Path(cls.temp.name)
        cls.ck = cls.path / "test.ckpt"
        cls.report = cls.path / "report.json"
        proc = subprocess.run([str(BIN), "train", "--epochs", "2", "--checkpoint", str(cls.ck), "--report", str(cls.report)], cwd=ROOT, capture_output=True, text=True, timeout=30)
        if proc.returncode:
            raise RuntimeError(proc.stderr)
    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
    def run_json(self, *args):
        p = subprocess.run([str(BIN), *map(str,args)], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True)
        return json.loads(p.stdout)
    def test_training(self):
        obj = json.loads(self.report.read_text())
        self.assertEqual(obj["history"][-1]["holdout"]["n"], 306)
        self.assertGreater(obj["history"][-1]["holdout"]["accuracy"], .9)
        self.assertLess(obj["history"][-1]["holdout"]["loss"], obj["initial_holdout"]["loss"])
    def test_eval_reproduces_report(self):
        direct=self.run_json("eval","--checkpoint",self.ck)
        expected=json.loads(self.report.read_text())["history"][-1]["holdout"]
        self.assertEqual(direct,expected)
    def test_inference(self):
        for slot,value in enumerate(["V6","V1","V3"]):
            result=self.run_json("infer","--checkpoint",self.ck,"--prefix",f"BOS S0 V6 S1 V1 S2 V3 ASK S{slot}")
            self.assertEqual(result["answer"],value)
            self.assertEqual(result["mode"],"synthetic_next_token")
    def test_seeded_sampling(self):
        params=("infer","--checkpoint",self.ck,"--temperature","1","--seed","35")
        self.assertEqual(self.run_json(*params),self.run_json(*params))
    def test_invalid_input(self):
        for args in [("train","--epochs","0"),("infer","--checkpoint",self.ck,"--prefix","unknown"),("eval","--checkpoint",self.path/"missing"),("bogus",),("inspect","--checkpoint",self.ck,"--oops","1")]:
            p=subprocess.run([str(BIN),*map(str,args)],cwd=ROOT,capture_output=True,text=True,timeout=5)
            self.assertNotEqual(p.returncode,0)
            self.assertIn("error:",p.stderr)
    def test_gradient_check(self):
        g=self.run_json("gradcheck")
        self.assertGreater(g["checks"],0)
        self.assertLess(g["max_absolute_error"],1e-5)
        self.assertLess(g["max_relative_error"],1e-4)

if __name__=="__main__":
    unittest.main(verbosity=2)
