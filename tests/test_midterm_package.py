"""CPU delivery-clock semantics and incomplete-evidence packaging gates."""
import importlib.util
from pathlib import Path
import unittest

path=Path(__file__).resolve().parent.parent/'scripts/build_midterm_package.py'
spec=importlib.util.spec_from_file_location('package_builder',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class EvidenceTests(unittest.TestCase):
    def test_amortized_tpot_accounts_for_speculative_first_burst(self):
        value=module.delivery_tpot_ms(dict(delivery_events=[dict(cumulative_tokens=3)],output_tokens=9,decode_delivery_ms=60))
        self.assertEqual(value,10)

    def test_no_decode_interval_for_single_burst_or_no_output(self):
        self.assertIsNone(module.delivery_tpot_ms(dict(delivery_events=[dict(cumulative_tokens=3)],output_tokens=3,decode_delivery_ms=0)))
        self.assertIsNone(module.delivery_tpot_ms(dict(delivery_events=[],output_tokens=0,decode_delivery_ms=None)))

    def test_ordinary_first_token_is_existing_amortized_definition(self):
        self.assertEqual(module.delivery_tpot_ms(dict(delivery_events=[dict(cumulative_tokens=1)],output_tokens=7,decode_delivery_ms=60)),10)


if __name__=='__main__':unittest.main()
