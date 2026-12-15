import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from tensor_methods import cp_als, rank_search, reconstruct, svd


class TensorTests(unittest.TestCase):
    def test_rank_one_real_and_complex(self):
        for a in ([1.,-2.],[1+1j,2-1j]):
            x=np.einsum('i,j,k->ijk',a,[3.,.5],[2.,4.])
            result=cp_als(x,1)
            np.testing.assert_allclose(reconstruct(result.factors,result.weights),x,atol=1e-10)
            self.assertTrue(result.converged)

    def test_zero(self):
        result,history=rank_search(np.zeros((2,2,2)),max_rank=3)
        self.assertEqual(result.relative_error,0)
        np.testing.assert_array_equal(reconstruct(result.factors,result.weights),np.zeros((2,2,2)))

    def test_rank_above_mode_size(self):
        x=np.array([0,1,1,0,1,0,0,0.]).reshape(2,2,2)
        r=cp_als(x,3,max_iter=80)
        self.assertEqual([f.shape for f in r.factors],[(2,3)]*3)
        self.assertTrue(np.isfinite(r.relative_error))
        self.assertLess(r.relative_error,1e-5)

    def test_best_rank_search_residual(self):
        x=np.random.default_rng(9).normal(size=(2,2,2))
        result,history=rank_search(x,3,max_iter=3,tol=0,restarts=2)
        self.assertEqual(result.relative_error,min(h['relative_error'] for h in history))

    def test_reproducible_and_input_unchanged(self):
        x=np.arange(8.).reshape(2,2,2); original=x.copy()
        a=cp_als(x,3,max_iter=10,seed=4); b=cp_als(x,3,max_iter=10,seed=4)
        self.assertEqual(a.relative_error,b.relative_error)
        np.testing.assert_array_equal(x,original)

    def test_svd_complex_rectangular(self):
        x=np.array([[1j,2],[3,4j],[2-1j,0]])
        u,s,vh=svd(x)
        np.testing.assert_allclose((u*s)@vh,x,atol=1e-12)

    def test_invalid(self):
        for x,rank in [(np.ones(2),1),(np.ones((2,2)),0),(np.full((2,2),np.nan),1)]:
            with self.assertRaises(ValueError): cp_als(x,rank)


class GaussianTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.binary=Path(cls.tmp.name)/'gauss'
        import shutil
        compiler=shutil.which('c++')
        if not compiler: raise unittest.SkipTest('C++17 compiler not installed')
        subprocess.run([compiler,'-std=c++17','-O2',str(Path(__file__).with_name('gaussian.cpp')),'-o',str(cls.binary)],check=True,capture_output=True)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def solve(self,a,b,trace=False):
        a=np.asarray(a); text=f'{a.shape[0]} {a.shape[1]}\n'
        text+='\n'.join(' '.join(map(str,[*row,rhs])) for row,rhs in zip(a,b))+'\n'
        return subprocess.run([str(self.binary),*(['--trace'] if trace else [])],input=text,text=True,capture_output=True,timeout=3,check=True).stdout

    def test_zero_and_unique(self):
        out=self.solve(np.eye(2),[0,0]); self.assertIn('x1 = 0',out); self.assertIn('x2 = 0',out)
        out=self.solve([[2,1],[1,-1]],[5,1]); self.assertIn('x1 = 2',out); self.assertIn('x2 = 1',out)

    def test_fractional_residual(self):
        a=np.array([[.2,.3],[.3,.7]]); b=np.array([.4,.9]); out=self.solve(a,b)
        values={int(line[1:line.index(' ')])-1:float(line.split('=')[1]) for line in out.splitlines() if line.startswith('x')}
        x=np.array([values[i] for i in range(2)])
        np.testing.assert_allclose(a@x,b,atol=1e-10)

    def test_inconsistent_ranks(self):
        out=self.solve([[1,1],[2,2]],[2,5]); self.assertIn('No solution',out)
        self.assertIn('rank(A) = 1',out); self.assertIn('rank([A|b]) = 2',out)

    def test_free_variables_and_zero_matrix(self):
        out=self.solve([[1,2]],[3]); self.assertIn('x2 = t2',out); self.assertIn('x1 = 3 + (-2)*t2',out)
        out=self.solve([[0,0],[0,0]],[0,0]); self.assertIn('rank(A) = 0',out); self.assertIn('Infinitely many',out)

    def test_overdetermined_and_trace(self):
        out=self.solve([[0,1],[1,0],[1,1]],[2,1,3],True)
        self.assertIn('swap R',out); self.assertIn('x1 = 1',out); self.assertIn('x2 = 2',out)

    def test_invalid(self):
        out=subprocess.run([str(self.binary)],input='-1 2\n',text=True,capture_output=True)
        self.assertEqual(out.returncode,2)


if __name__ == '__main__': unittest.main()
