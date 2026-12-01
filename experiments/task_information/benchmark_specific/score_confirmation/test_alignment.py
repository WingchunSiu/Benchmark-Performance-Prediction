"""Contract checks: formatting must not silently omit the task or answering conditions."""
import unittest

from alignment_core import ANSWER_PREFIX, predictor_text


class AlignmentTests(unittest.TestCase):
    def test_preserves_original_completion_byte_for_byte(self):
        text = 'Instructions\nDemo with answer.\nQuestion: x\nOptions:\nA. a\nB. b\n'+ANSWER_PREFIX
        self.assertEqual(predictor_text(text=text), text)

    def test_preserves_chat_body_and_does_not_mutate_solver_message(self):
        body = 'Keep Answer: tokens inside the question.\nA) a\nB) b\n'
        messages = [dict(role='user', content=body)]
        self.assertEqual(predictor_text(messages=messages), body+'\n'+ANSWER_PREFIX)
        self.assertEqual(messages, [dict(role='user', content=body)])
        self.assertEqual(predictor_text(text=body), predictor_text(messages=messages))

    def test_idempotent_and_does_not_strip_content(self):
        body = 'Leading and trailing whitespace are input content.  \n'
        value = predictor_text(text=body)
        self.assertTrue(value.startswith(body))
        self.assertEqual(predictor_text(text=value), value)

    def test_unsupported_inputs_fail_instead_of_losing_information(self):
        for args in [{},dict(text='x',messages=[]),dict(messages=[dict(role='system',content='x')]),
                     dict(messages=[dict(role='user',content='x'),dict(role='assistant',content='y')]),
                     dict(messages=[dict(role='user',content=[dict(type='image')])])]:
            with self.assertRaises(ValueError):
                predictor_text(**args)


if __name__ == '__main__':
    unittest.main()
