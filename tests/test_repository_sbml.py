import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix

from benchmarks.repository_sbml import ATOMS, bind, screen, prepare


class RepositoryModels(unittest.TestCase):
    def test_sha_guard(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'bad.xml.gz'
            p.write_bytes(b'invalid')
            with self.assertRaisesRegex(ValueError,'checksum'):
                bind(p,'0'*64,False)

    def test_unaccounted_hydrogen_rejected(self):
        E = np.zeros((len(ATOMS),1))
        E[2,0] = 1.
        member = (csr_matrix([[0.]]),E,np.ones(1))
        status,_,blank,error = screen(member,np.array([[0.,1.]]))
        self.assertEqual(status,'excluded')
        self.assertEqual(blank,1.)
        self.assertEqual(error,2.)

    def test_shared_pool(self):
        E = np.zeros((len(ATOMS),1))
        E[[1,2,-4,-1],0] = [12.,24.,-13.,-1.]
        member = (csr_matrix([[0.]]),E,np.ones(1))
        limit = np.array([[0.,1.]])
        self.assertEqual(screen(member,limit)[0],'active')
        self.assertEqual(screen(member,limit*0)[0],'zero')
        fn = prepare([(member,limit*1e-6),(member,limit*0.)])
        available = np.ones((4,len(ATOMS)))
        result = fn(available,available,1.,True,False)
        np.testing.assert_allclose(result[:,2],[.00018,.000204,.000204,.000228])
        with self.assertRaisesRegex(RuntimeError,'substrate limitation'):
            fn(available,available*0.,1.,True,False)
