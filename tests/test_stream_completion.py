import json
from unittest.mock import Mock
import pytest
from agi_interactive import ConversationEngine


@pytest.mark.parametrize('terminal', [None, 'done', 'finish_reason'])
def test_only_complete_streams_are_saved(terminal):
    events = []
    memory = Mock()
    memory.recent.return_value = []
    chunk = lambda delta, **extra: 'data: ' + json.dumps({'choices': [{'delta': delta, **extra}]})
    lines = [chunk({'content': 'Hello'})]
    if terminal == 'done': lines.append('data: [DONE]')
    if terminal == 'finish_reason': lines.append(chunk({}, finish_reason='stop'))
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.iter_lines.return_value = lines
    engine = ConversationEngine(memory=memory, publish=events.append, base_url='http://unused',
                                model='fixture', system_prompt='AIVA', stream=Mock(return_value=response))
    engine.answer('hello', 'request-1')
    if terminal:
        memory.add_exchange.assert_called_once_with('hello', 'Hello')
        assert events[-1]['type'] == 'done'
    else:
        memory.add_exchange.assert_not_called()
        assert events[-1]['type'] == 'error'


def test_length_finish_is_not_saved():
    events = []
    memory = Mock()
    memory.recent.return_value = []
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.iter_lines.return_value = [
        'data: ' + json.dumps({'choices': [{'delta': {'content': 'Partial'}, 'finish_reason': 'length'}]}),
        'data: [DONE]',
    ]
    ConversationEngine(memory=memory, publish=events.append, base_url='http://unused',
                       model='fixture', system_prompt='AIVA', stream=Mock(return_value=response)).answer('hello')
    memory.add_exchange.assert_not_called()
    assert events[-1]['type'] == 'error'
    assert 'incomplete' in events[-1]['content']


def test_stream_error_after_partial_response_is_not_saved():
    events = []
    memory = Mock()
    memory.recent.return_value = []
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.iter_lines.return_value = [
        'data: ' + json.dumps({'choices': [{'delta': {'content': 'Partial'}}]}),
        'data: ' + json.dumps({'error': {'message': 'Model failed'}}),
        'data: [DONE]',
    ]
    ConversationEngine(memory=memory, publish=events.append, base_url='http://unused',
                       model='fixture', system_prompt='AIVA', stream=Mock(return_value=response)).answer('hello')
    memory.add_exchange.assert_not_called()
    assert events[-1]['type'] == 'error'
    assert 'Model failed' in events[-1]['content']


@pytest.mark.parametrize('question', [
    'What time is it in Tokyo?',
    'What is the date of the concert?',
    'What time is it in Tokyo and what is the date?',
])
def test_qualified_time_questions_use_model(question):
    events = []
    memory = Mock()
    memory.recent.return_value = []
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.iter_lines.return_value = [
        'data: ' + json.dumps({'choices': [{'delta': {'content': 'A qualified answer'}, 'finish_reason': 'stop'}]}),
        'data: [DONE]',
    ]
    stream = Mock(return_value=response)
    ConversationEngine(memory=memory, publish=events.append, base_url='http://unused',
                       model='fixture', system_prompt='AIVA', stream=stream).answer(question)
    stream.assert_called_once()
    memory.add_exchange.assert_called_once_with(question, 'A qualified answer')
    assert events[-1]['type'] == 'done'


def test_invalid_token_metrics_do_not_turn_saved_reply_into_error():
    events = []
    memory = Mock()
    memory.recent.return_value = []
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.iter_lines.return_value = [
        'data: ' + json.dumps({'choices': [{'delta': {'content': 'Hello'}, 'finish_reason': 'stop'}]}),
        'data: ' + json.dumps({'choices': [], 'usage': {'prompt_tokens': 'invalid', 'completion_tokens': 7},
                               'timings': {'prompt_n': 5}}),
        'data: [DONE]',
    ]
    ConversationEngine(memory=memory, publish=events.append, base_url='http://unused',
                       model='fixture', system_prompt='AIVA', stream=Mock(return_value=response)).answer('hello')
    memory.add_exchange.assert_called_once_with('hello', 'Hello')
    assert events[-1]['type'] == 'done'
    assert events[-1]['metrics']['total_tokens'] == 12
