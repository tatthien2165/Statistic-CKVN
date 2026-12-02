import json
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import app
import pandas as pd


VALID_ANALYSIS = {
    'title': 'Market snapshot',
    'summary': 'Price momentum is mixed.',
    'bullets': ['Volatility remains elevated.'],
    'indicators': [
        {'name': 'Momentum', 'status': 'neutral', 'analysis': 'No clear direction.'}
    ],
    'recommendation': {
        'action': 'HOLD',
        'confidence': 55,
        'reason': 'Signals are mixed.',
        'disclaimer': 'Informational only.',
    },
}

FALLBACK = {
    'title': 'Rule-based',
    'summary': 'Fallback summary.',
    'bullets': [],
    'indicators': [],
    'recommendation': {
        'action': 'HOLD',
        'confidence': 50,
        'reason': 'No model response.',
        'disclaimer': 'Informational only.',
    },
}

SNAPSHOT = {
    'ticker': 'HPG',
    'interval': '1D',
    'signal': 'Normal',
    'close': 25.5,
    'poc': 25.0,
    'vah': 26.0,
    'val': 24.0,
    'z_score': 0.3,
    'p_value': 0.6,
    'roll_skew': 0.1,
    'rel_z_score': 0.2,
    'acceleration': 0.01,
    'prob_up': 52.0,
    'ev': 0.1,
    'ml_acc': 50.0,
    'mean_close': 25.0,
    'std_close': 2.0,
    'mean_log_return': 0.001,
    'std_log_return': 0.02,
    'skew': 0.1,
}


class AiAnalysisTests(unittest.TestCase):
    def test_validates_response_and_adds_provider_metadata(self):
        result = app.validate_ai_analysis(
            json.dumps(VALID_ANALYSIS), FALLBACK, 'Gemini', 'gemini-2.5-flash'
        )

        self.assertEqual(result['provider'], 'Gemini')
        self.assertEqual(result['model'], 'gemini-2.5-flash')
        self.assertEqual(result['recommendation']['action'], 'HOLD')

    def test_rejects_unsupported_recommendation_action(self):
        invalid = dict(VALID_ANALYSIS)
        invalid['recommendation'] = dict(VALID_ANALYSIS['recommendation'], action='STRONG BUY')

        with self.assertRaisesRegex(ValueError, 'unsupported recommendation action'):
            app.validate_ai_analysis(json.dumps(invalid), FALLBACK, 'Gemini', 'model')

    @patch.dict(os.environ, {'GEMINI_API_KEY': 'gemini-test', 'GITHUB_MODELS_TOKEN': 'github-test'})
    @patch('app.generate_gemini_analysis')
    @patch('app.generate_github_models_analysis')
    def test_tries_gemini_first_then_github_fallback(self, github, gemini):
        gemini.side_effect = RuntimeError('Gemini unavailable')
        github.return_value = dict(VALID_ANALYSIS, provider='GitHub Models', model='github-model')

        result = app.build_ai_analysis(SNAPSHOT)

        self.assertEqual(result['provider'], 'GitHub Models')
        gemini.assert_called_once()
        github.assert_called_once()

    @patch.dict(os.environ, {'GEMINI_API_KEY': 'gemini-test', 'GITHUB_MODELS_TOKEN': 'github-test'})
    @patch('app.generate_gemini_analysis', side_effect=RuntimeError('Gemini unavailable'))
    @patch('app.generate_github_models_analysis', side_effect=RuntimeError('GitHub unavailable'))
    @patch('app.build_fallback_ai_analysis', return_value=dict(FALLBACK))
    def test_uses_rules_when_both_providers_fail(self, fallback, github, gemini):
        result = app.build_ai_analysis(SNAPSHOT)

        self.assertEqual(result['provider'], 'Rule-based')
        self.assertIsNone(result['model'])
        gemini.assert_called_once()
        github.assert_called_once()

    @patch.dict(os.environ, {}, clear=True)
    @patch('app.generate_gemini_analysis')
    @patch('app.generate_github_models_analysis')
    @patch('app.build_fallback_ai_analysis', return_value=dict(FALLBACK))
    def test_uses_rule_based_analysis_when_no_api_keys(self, fallback, github, gemini):
        result = app.build_ai_analysis(SNAPSHOT)

        self.assertEqual(result['provider'], 'Rule-based')
        self.assertIsNone(result['model'])
        gemini.assert_not_called()
        github.assert_not_called()

    @patch.dict(os.environ, {'GEMINI_API_KEY': 'gemini-test', 'GEMINI_MODEL': 'test-model'})
    @patch('google.genai.Client')
    def test_gemini_request_uses_configured_model(self, client_factory):
        client = MagicMock()
        client.models.generate_content.return_value = SimpleNamespace(text=json.dumps(VALID_ANALYSIS))
        client_factory.return_value.__enter__.return_value = client

        result = app.generate_gemini_analysis(SNAPSHOT, FALLBACK)

        self.assertEqual(result['model'], 'test-model')
        client.models.generate_content.assert_called_once()
        request = client.models.generate_content.call_args.kwargs
        self.assertEqual(request['model'], 'test-model')
        self.assertEqual(request['config'].response_mime_type, 'application/json')
        client_factory.assert_called_once()

    @patch('app.urllib.request.urlopen')
    def test_github_models_fallback_response_is_validated(self, urlopen):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            'choices': [{'message': {'content': json.dumps(VALID_ANALYSIS)}}]
        }).encode('utf-8')
        urlopen.return_value = response

        result = app.generate_github_models_analysis(SNAPSHOT, FALLBACK, 'github-test')

        self.assertEqual(result['provider'], 'GitHub Models')
        self.assertEqual(result['model'], app.GITHUB_MODELS_NAME)
        urlopen.assert_called_once()


class VnstockIntegrationTests(unittest.TestCase):
    @patch.dict(os.environ, {'VNSTOCK_SOURCE': 'ssi'})
    @patch('app.load_cached_frame', return_value=None)
    @patch('app.save_cached_frame')
    def test_fetch_stock_data_uses_v6_market_equity_ohlcv(self, save_cache, load_cache):
        source_data = pd.DataFrame({
            'time': ['2026-12-01'],
            'open': [10.0],
            'high': [11.0],
            'low': [9.5],
            'close': [10.5],
            'volume': [1000],
        })
        market = MagicMock()
        market.equity.return_value.ohlcv.return_value = source_data
        fake_vnstock = types.ModuleType('vnstock')
        fake_vnstock.Market = MagicMock(return_value=market)

        with patch.dict(sys.modules, {'vnstock': fake_vnstock}):
            result = app.fetch_stock_data('HPG', '2026-12-01', '2026-12-02', '1D')

        self.assertEqual(result.iloc[0]['Close'], 10.5)
        fake_vnstock.Market.assert_called_once_with('ssi')
        market.equity.assert_called_once_with('HPG')
        market.equity.return_value.ohlcv.assert_called_once_with(
            start='2026-12-01',
            end='2026-12-02',
            interval='1D',
            compat='v5',
        )
        load_cache.assert_called_once_with('HPG', '2026-12-01', '2026-12-02', '1D', 'ssi')
        save_cache.assert_called_once()

    @patch.dict(os.environ, {'VNSTOCK_SOURCE': 'fhsc'})
    @patch('app.load_cached_frame', return_value=None)
    @patch('app.save_cached_frame')
    def test_fetch_vnindex_data_uses_v6_market_index_ohlcv(self, save_cache, load_cache):
        source_data = pd.DataFrame({
            'time': ['2026-12-01'],
            'open': [1300.0],
            'high': [1310.0],
            'low': [1295.0],
            'close': [1305.0],
            'volume': [1000000],
        })
        market = MagicMock()
        market.index.return_value.ohlcv.return_value = source_data
        fake_vnstock = types.ModuleType('vnstock')
        fake_vnstock.Market = MagicMock(return_value=market)

        with patch.dict(sys.modules, {'vnstock': fake_vnstock}):
            result = app.fetch_vnindex_data('2026-12-01', '2026-12-02', '1D')

        self.assertEqual(result.iloc[0]['Close'], 1305.0)
        fake_vnstock.Market.assert_called_once_with('fhsc')
        market.index.assert_called_once_with('VNINDEX')
        load_cache.assert_called_once_with('VNINDEX', '2026-12-01', '2026-12-02', '1D', 'fhsc')
        save_cache.assert_called_once()

    @patch.dict(os.environ, {}, clear=True)
    def test_requires_an_explicit_vnstock_source(self):
        with self.assertRaisesRegex(ValueError, 'VNSTOCK_SOURCE'):
            app.get_vnstock_source()


if __name__ == '__main__':
    unittest.main()
