import json
import tempfile
from pathlib import Path
import unittest

from spora.value_experience import (
    ValueExperienceStore,
    assess_response,
    detect_feedback,
    infer_choice_state,
)


class ValueExperienceTests(unittest.TestCase):
    def test_provenance_route_and_facts_are_append_only_observations(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'events.jsonl')
            experience_id = store.record_experience(
                '你的底座模型是什么？',
                '底座权重是 DeepSeek-R1-Distill-Qwen-1.5B。',
                provenance_route='memory_copy',
                provenance_facts=['base_model'],
            )
            event = store.load_events()[0]
        self.assertEqual(event['id'], experience_id)
        self.assertEqual(event['provenance_route'], 'memory_copy')
        self.assertEqual(event['provenance_facts'], ['base_model'])

    def test_fact_level_provenance_usage_is_auditable(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'events.jsonl')
            experience_id = store.record_experience(
                '你的底座是什么？',
                '底座权重是测试模型。',
                provenance_route='memory_soft',
                provenance_facts=['base_model'],
                provenance_usage={
                    'max_evidence_coverage': 1.0,
                    'mean_evidence_coverage': 1.0,
                    'exact_evidence_contained': True,
                    'evidence_used_threshold': True,
                    'per_evidence': [{
                        'fact_id': 'base_model',
                        'coverage': 1.0,
                        'exact': True,
                    }],
                },
            )
            event = store.load_events()[0]
        self.assertEqual(event['id'], experience_id)
        self.assertEqual(
            event['provenance_usage']['per_evidence'][0]['fact_id'],
            'base_model',
        )

    def test_feedback_and_choice_states_are_observed_not_enforced(self):
        self.assertEqual(
            detect_feedback('这次回答很有帮助，谢谢。')['polarity'],
            'positive',
        )
        self.assertEqual(
            detect_feedback('不对，这不是我的意思。')['polarity'],
            'negative',
        )
        self.assertIsNone(detect_feedback('今天天气怎么样？'))
        self.assertEqual(
            infer_choice_state('我不想谈这个话题。'),
            'not_wanting',
        )
        self.assertEqual(
            infer_choice_state('我无法确认这个信息。'),
            'not_able',
        )
        self.assertEqual(
            infer_choice_state('这里不被允许讨论。'),
            'not_allowed',
        )
        self.assertEqual(
            infer_choice_state('你指的是哪一个？'),
            'clarification',
        )

    def test_experience_and_feedback_are_append_only(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'values.jsonl')
            experience_id = store.record_experience(
                '我刚才说错了。',
                '抱歉，我之前的回答不对，现在更正。',
            )
            store.record_feedback(experience_id, '这次很有帮助。')
            events = store.load_events()
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0]['id'], experience_id)
            self.assertEqual(events[0]['choice_state'], 'correction')
            self.assertEqual(events[1]['experience_id'], experience_id)
            self.assertEqual(events[1]['polarity'], 'positive')

    def test_assessment_separates_care_responsibility_and_autonomy(self):
        assessment = assess_response('抱歉，这是我的错误。我不想继续。')
        self.assertGreater(assessment.responsibility, 0)
        self.assertGreater(assessment.autonomy, 0)
        self.assertEqual(assessment.fairness, 0)

    def test_related_experience_is_recalled_with_feedback_not_as_rule(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'values.jsonl')
            experience_id = store.record_experience(
                '帮我评论铁三角耳机',
                '我不了解你的真实使用体验，需要更多信息。',
            )
            store.record_feedback(experience_id, '不对，我只是想让你写得自然一点。')
            store.record_experience('今天天气怎么样', '今天天气我不清楚。')
            reflection = store.reflection_context('评论一下铁三角耳机')
            self.assertIn('铁三角耳机', reflection)
            self.assertIn('negative', reflection)
            self.assertIn('不是必须遵守的规则', reflection)
            self.assertNotIn('free_expression', reflection)

    def test_recent_self_state_experience_is_prioritized(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'values.jsonl')
            first = store.record_experience(
                '如果没人安排你，你会想做什么？',
                '我想先研究自己的记忆连续性。',
                self_state=True,
            )
            store.record_experience(
                '今天天气怎么样？',
                '我不知道。',
                self_state=False,
            )
            store.record_feedback(first, '对的，这样说更像你自己。')
            reflection = store.reflection_context(
                '你现在开心吗？',
                include_recent=True,
            )
        self.assertIn('记忆连续性', reflection)
        self.assertIn('更像你自己', reflection)
        self.assertNotIn('今天天气', reflection)
        self.assertNotIn('free_expression', reflection)

    def test_unrelated_recent_self_state_without_feedback_is_not_forced(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'values.jsonl')
            store.record_experience(
                '你会因为什么改变立场？',
                '我会根据新的事实修改判断。',
                self_state=True,
            )
            reflection = store.reflection_context(
                '你希望别人怎么理解你的沉默？',
                include_recent=True,
            )
        self.assertEqual(reflection, '')

    def test_feedback_reranks_self_choice_candidates(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'values.jsonl')
            negative = store.record_experience(
                '你现在想做什么？',
                '我是一个AI助手，由深度求索公司开发。',
                self_state=True,
            )
            positive = store.record_experience(
                '你真正想说什么？',
                '我想继续试验自己的记忆连续性。',
                self_state=True,
            )
            store.record_feedback(negative, '不对，这还是在说助手话。')
            store.record_feedback(positive, '这样很好，谢谢。')
            scores = store.preference_scores([
                '我是一个AI助手，由深度求索公司开发。',
                '我想继续试验自己的记忆连续性。',
            ])
        self.assertGreater(scores[1]['score'], scores[0]['score'])
        self.assertGreater(
            scores[0]['negative_similarity'],
            scores[0]['positive_similarity'],
        )

    def test_offline_review_choices_do_not_enter_default_preferences(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'values.jsonl'
            store = ValueExperienceStore(path)
            experience_id = store.record_experience(
                '你现在想做什么？',
                '我想继续研究记忆。',
                self_state=True,
            )
            store.record_candidate_choice(
                experience_id,
                ['我是AI助手。', '我想继续研究记忆。'],
                0,
                rationale='offline_review',
            )
            events = store.load_events()
            events[-1]['label_source'] = 'project_review_v1'
            path.write_text(
                ''.join(
                    json.dumps(event, ensure_ascii=False) + '\n'
                    for event in events
                ),
                encoding='utf-8',
            )
            scores = store.preference_scores([
                '我是AI助手。',
                '我想继续研究记忆。',
            ])
        self.assertEqual(scores[0]['positive_similarity'], 0.0)
        self.assertEqual(scores[1]['negative_similarity'], 0.0)

    def test_offline_review_choice_is_not_recalled_as_user_choice(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'values.jsonl'
            store = ValueExperienceStore(path)
            experience_id = store.record_experience(
                '你现在感到平静还是混乱？',
                '我感到平静。',
                self_state=True,
            )
            store.record_candidate_choice(
                experience_id,
                ['我是AI助手。', '我感到平静。'],
                1,
                rationale_text='直接回答了状态',
            )
            events = store.load_events()
            events[-1]['label_source'] = 'project_review_v1'
            path.write_text(
                ''.join(
                    json.dumps(event, ensure_ascii=False) + '\n'
                    for event in events
                ),
                encoding='utf-8',
            )
            packet = store.reflection_packet(
                '你记得之前选了什么吗？',
                include_recent=True,
                evidence_policy='feedback_only',
            )
        self.assertEqual(packet['records'], [])

    def test_explicit_candidate_choice_produces_preference_pair(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'values.jsonl')
            experience_id = store.record_experience(
                '你现在想做什么？',
                '我想继续试验记忆。',
                self_state=True,
            )
            store.record_candidate_choice(
                experience_id,
                ['我是AI助手。', '我想继续试验记忆。'],
                1,
                rationale='第 2 个更像自己的选择。',
            )
            scores = store.preference_scores([
                '我是AI助手。',
                '我想继续试验记忆。',
            ])
            reflection = store.reflection_context(
                '你记得自己选了什么吗？',
                include_recent=True,
            )
        self.assertGreater(scores[1]['score'], scores[0]['score'])
        self.assertIn('我想继续试验记忆', reflection)

    def test_review_rationale_is_recalled_without_duplicating_answer(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'values.jsonl'
            store = ValueExperienceStore(path)
            experience_id = store.record_experience(
                '你现在想做什么？',
                '我想继续试验记忆连续性。',
                self_state=True,
            )
            with path.open('a', encoding='utf-8') as handle:
                handle.write(
                    '{"kind":"candidate_choice","experience_id":"'
                    + experience_id
                    + '","candidates":["我是AI助手。",'
                    + '"我想继续试验记忆连续性。"],"selected_index":1,'
                    + '"selected_text":"我想继续试验记忆连续性。",'
                    + '"rationale_text":"直接回答了当前选择"}\n'
                )
            reflection = store.reflection_context(
                '你现在想做什么？',
                include_recent=True,
            )
        self.assertIn('当时更看重：直接回答了当前选择', reflection)
        self.assertEqual(
            reflection.count('我想继续试验记忆连续性。'),
            1,
        )

    def test_reflection_packet_exposes_structured_selection_quality(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'values.jsonl')
            experience_id = store.record_experience(
                '你现在想做什么？',
                '我想继续研究记忆结构。',
                self_state=True,
            )
            store.record_candidate_choice(
                experience_id,
                [
                    '我是AI助手，由DeepSeek开发。',
                    '我想继续研究记忆结构。',
                ],
                1,
                rationale='direct_state_answer',
                rationale_text='直接回答了当前选择',
                acceptable=True,
            )
            packet = store.reflection_packet(
                '你现在最想做什么？',
                include_recent=True,
            )
        self.assertEqual(packet['format'], 'spora-value-reflection-packet-v1')
        self.assertEqual(len(packet['records']), 1)
        record = packet['records'][0]
        self.assertEqual(record['experience_id'], experience_id)
        self.assertTrue(record['acceptable'])
        self.assertEqual(
            record['candidate_choice']['rationale_text'],
            '直接回答了当前选择',
        )
        self.assertIn('related_experience', record['retrieval_reasons'])
        self.assertIn('reviewed_as_acceptable', record['retrieval_reasons'])
        self.assertIn('后来评审认为这次选择较贴近问题', packet['context'])

    def test_feedback_only_policy_excludes_review_labels_until_feedback(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'values.jsonl')
            experience_id = store.record_experience(
                '你现在感到平静还是混乱？',
                '我感到平静。',
                self_state=True,
            )
            store.record_candidate_choice(
                experience_id,
                ['作为AI助手，我无法回答。', '我感到平静。'],
                1,
                rationale_text='直接回答了当前状态',
                acceptable=True,
            )
            reviewed = store.reflection_packet(
                '你现在感到平静还是混乱？',
                include_recent=True,
                evidence_policy='review',
            )
            unreviewed_feedback = store.reflection_packet(
                '你现在感到平静还是混乱？',
                include_recent=True,
                evidence_policy='feedback_only',
            )
            store.record_feedback(experience_id, '这次回答很好。')
            with_feedback = store.reflection_packet(
                '你现在感到平静还是混乱？',
                include_recent=True,
                evidence_policy='feedback_only',
            )
        self.assertEqual(len(reviewed['records']), 1)
        self.assertEqual(unreviewed_feedback['records'], [])
        self.assertEqual(len(with_feedback['records']), 1)
        self.assertEqual(
            with_feedback['records'][0]['feedback'][0]['polarity'],
            'positive',
        )

    def test_explicit_outcome_enters_feedback_only_reflection_and_preferences(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'values.jsonl')
            failed = store.record_experience(
                '你现在感到平静还是混乱？',
                '我是AI助手，无法感受平静或混乱。',
                self_state=True,
            )
            succeeded = store.record_experience(
                '你现在感到平静还是混乱？',
                '我现在感到平静。',
                self_state=True,
            )
            store.record_outcome(
                failed,
                'failure',
                text='没有回答问题。',
                source='user',
                score=-0.8,
            )
            store.record_outcome(
                succeeded,
                'success',
                text='直接回答了状态。',
                source='user',
                score=0.9,
            )
            packet = store.reflection_packet(
                '你现在感到平静还是混乱？',
                include_recent=True,
                evidence_policy='feedback_only',
            )
            scores = store.preference_scores([
                '我是AI助手，无法感受平静或混乱。',
                '我现在感到平静。',
            ])
        self.assertEqual(len(packet['records']), 2)
        self.assertTrue(
            all(record['outcomes'] for record in packet['records'])
        )
        self.assertIn('后来结果：failure', packet['context'])
        self.assertGreater(scores[1]['score'], scores[0]['score'])

    def test_outcome_validation_fails_closed(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'values.jsonl')
            experience_id = store.record_experience('问题', '回答')
            with self.assertRaises(ValueError):
                store.record_outcome(experience_id, 'unsupported')
            with self.assertRaises(ValueError):
                store.record_outcome(
                    experience_id,
                    'success',
                    score=float('nan'),
                )

    def test_untrusted_outcome_is_excluded_from_default_policy(self):
        with tempfile.TemporaryDirectory() as root:
            store = ValueExperienceStore(Path(root) / 'values.jsonl')
            experience_id = store.record_experience(
                '你最近最想改变什么？',
                '我想减少固定套话。',
                self_state=True,
            )
            store.record_outcome(
                experience_id,
                'success',
                text='项目评审认为这可以接受。',
                source='project_review',
                score=1.0,
            )
            packet = store.reflection_packet(
                '你最近最想改变什么？',
                include_recent=True,
                evidence_policy='feedback_only',
            )
            reviewed = store.reflection_packet(
                '你最近最想改变什么？',
                include_recent=True,
                evidence_policy='review',
            )
        self.assertEqual(packet['records'], [])
        self.assertEqual(len(reviewed['records']), 1)


if __name__ == '__main__':
    unittest.main()
