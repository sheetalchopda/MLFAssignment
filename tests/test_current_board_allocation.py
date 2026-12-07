"""Regression guard against reintroducing the pre-enhancement INR 0 HFT budget."""
from pathlib import Path
import json
import unittest
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

class TestBoardAllocation(unittest.TestCase):
    def test_current_budget_balances(self):
        d=pd.read_csv(ROOT/'outputs'/'m11_board_allocation.csv')
        self.assertEqual(len(d),8)
        self.assertAlmostEqual(float(d.INR_crore.sum()),1000)
        self.assertAlmostEqual(float(d.Conditional_initial_stage_cap_INR_crore.sum()),58.1)
        self.assertAlmostEqual(float(d.Remaining_reserved_INR_crore.sum()),941.9)
        self.assertAlmostEqual(float(d.Automatic_live_risk_release_INR_crore.sum()),0)
        self.assertTrue((abs(d.INR_crore-d.Conditional_initial_stage_cap_INR_crore-d.Remaining_reserved_INR_crore)<1e-7).all())
    def test_hft_envelope_is_ten_not_zero(self):
        d=pd.read_csv(ROOT/'outputs'/'m11_board_allocation.csv').set_index('Capital_bucket')
        self.assertAlmostEqual(float(d.loc['HFT research and conditional trading','INR_crore']),10)
        self.assertAlmostEqual(float(d.loc['Liquidity reserve','INR_crore']),260)
        self.assertAlmostEqual(float(d.loc['HFT research and conditional trading','Conditional_initial_stage_cap_INR_crore']),3)
        self.assertAlmostEqual(float(d.loc['HFT research and conditional trading','Remaining_reserved_INR_crore']),7)
    def test_results_json_and_current_budget(self):
        d=json.loads((ROOT/'outputs'/'results.json').read_text())['modules']['11']
        self.assertEqual(d['hft_planning_envelope_crore'],10)
        self.assertEqual(d['hft_conditional_live_pilot_crore'],2)
        self.assertEqual(d['hft_future_scaling_reserve_crore'],7)
        self.assertIs(d['hft_live_trading_approved'],False)
        self.assertAlmostEqual(d['total_crore'],1000)
        ledger=pd.read_csv(ROOT/'Proposed_Staged_Board_Allocation_INR_crore.csv')
        out=pd.read_csv(ROOT/'outputs'/'m11_board_allocation.csv')
        self.assertTrue(ledger.equals(out))

if __name__=='__main__':unittest.main()
