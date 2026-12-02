import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import app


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


if __name__ == '__main__':
    unittest.main()
