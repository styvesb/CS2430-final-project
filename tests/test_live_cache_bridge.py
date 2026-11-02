"""CPU checks of the one-pool, ordered demand-only execution binding."""
import unittest
from unittest.mock import patch
import torch
from residency.cache import TorchExpertStore
from residency.vllm_storage import CachedExecution


class LiveCacheBridgeTests(unittest.TestCase):
    def test_global_pool_across_layers_and_forwards(self):
        weights={(l,e):(torch.tensor([float(l*128+e)]),) for l in range(2) for e in range(128)}
        store=TorchExpertStore(weights,8*4,device='cpu')
        def kernel(x,buffers,routing,ids):
            return x + (buffers[0][ids,0]*routing).sum(dim=1,keepdim=True)
        with patch('residency.vllm_storage.create_expert_store',return_value=store), patch(
                'residency.execution.vllm_unquantized_kernel',side_effect=kernel):
            execution=CachedExecution(object(),32)
            ids=torch.arange(16).reshape(2,8)
            routing=torch.full((2,8),1/8)
            x=torch.zeros(2,1)
            for _ in range(2):
                for layer in range(2):
                    actual=execution.apply(layer,x,routing,ids)
                    torch.testing.assert_close(actual,(ids.float()+layer*128).mean(dim=1,keepdim=True))
                self.assertFalse(execution.scheduler.active)
            self.assertIs(execution.scheduler.cache.store,store)
            self.assertEqual(len(execution.cache.resident),8)
            self.assertGreater(execution.cache.evictions,0)
            self.assertEqual(execution.executed_layers,{0,1})

    def test_out_of_order_failure_clears_pass(self):
        weights={(l,e):(torch.zeros(1),) for l in range(2) for e in range(128)}
        store=TorchExpertStore(weights,32,device='cpu')
        with patch('residency.vllm_storage.create_expert_store',return_value=store):
            execution=CachedExecution(object(),32)
        with self.assertRaises(RuntimeError):
            execution.apply(1,torch.zeros(1,1),torch.ones(1,1),torch.zeros(1,1,dtype=torch.long))
        self.assertFalse(execution.scheduler.active)


if __name__=='__main__':
    unittest.main()
