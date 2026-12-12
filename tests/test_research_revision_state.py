import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_state import RevisionState
from spora.research_revision_spans import RevisionSpan


class RevisionStateTests(unittest.TestCase):
    def test_location_transfer_tracks_current_and_first_location(self):
        state = RevisionState()
        question = '小安把蓝伞放在门边，阿澄随后把伞拿到车里。现在蓝伞在哪里？只回答位置。'
        state.observe(question)
        self.assertEqual(state.locations, {'蓝伞': '车里'})
        self.assertEqual(state.location_history['蓝伞'], ['门边', '车里'])
        self.assertEqual(state.answer(question), '车里。')
        self.assertEqual(state.answer('如果车里没有，回哪里找？'), '门边。')
        self.assertIn('memory.changed', [event['kind'] for event in state.ledger_events])
        restored = RevisionState()
        restored.restore(state.snapshot())
        self.assertEqual(restored.locations, state.locations)
        self.assertEqual(restored.location_history, state.location_history)

    def test_purchase_replacement_resolves_final_item_and_quantity(self):
        state = RevisionState()
        state.observe('我原本要买两斤苹果。')
        self.assertEqual(state.answer('我原本要买两斤苹果。'), '你原本要买两斤苹果。')
        state.observe('后来决定不吃苹果，改买三斤梨。只回答最终买什么和数量。')
        self.assertEqual(state.facts['purchase'], '三斤梨')
        self.assertEqual(
            state.answer('只回答最终买什么和数量。'),
            '三斤梨。',
        )
        self.assertEqual(
            [event['kind'] for event in state.ledger_events].count('fact.recorded'),
            2,
        )

    def test_explicit_time_updates_are_stored_and_queries_are_deterministic(self):
        state = RevisionState()
        state.observe("会议最初安排在明天上午九点。")
        self.assertEqual(state.answer("会议几点？只回答时间。"), "明天上午九点。")
        state.observe("后来改到明天下午四点半。")
        self.assertEqual(state.answer("后来改到明天下午四点半。"), "明天下午四点半。")
        self.assertEqual(state.answer("最终几点？只回答时间。"), "明天下午四点半。")
        self.assertEqual(state.answer("最早旧时间是什么？"), "明天上午九点。")
        self.assertIsNone(state.answer("最终时间和地点要求是什么？"))
        snapshot = state.snapshot()
        restored = RevisionState()
        restored.restore(snapshot)
        self.assertEqual(restored.answer("最终几点？只回答时间。"), "明天下午四点半。")

        learned = RevisionState()
        learned.observe_spans("会议最初安排在明天上午九点。", [])
        learned.observe_spans("后来改到明天下午三点。", [])
        self.assertEqual(learned.answer("最终几点？只回答时间。"), "明天下午三点。")
        estimated = RevisionState()
        estimated.observe_spans("列车最初预计晚上七点到站。", [])
        estimated.observe_spans("后来改到晚上八点二十。", [])
        self.assertEqual(estimated.answer("最终几点？只回答时间。"), "晚上八点二十。")

    def test_typed_constraints_are_part_of_revision_state_and_persist(self):
        state = RevisionState()
        state.observe('请用三条编号事项回答。')
        state.observe('把编号事项改成两条，最后再写“请确认”。')
        state.observe('撤回编号要求，不用编号了。')
        expected = state.constraint_state().json()
        self.assertEqual(
            state.answer('只输出当前约束状态 JSON，不要解释。'),
            expected,
        )
        self.assertEqual(
            state.constraint_lifecycle.current_scope,
            'conversation',
        )
        self.assertEqual(
            state.constraint_lifecycle.compile_constraints().active['ends_with'],
            '请确认',
        )
        self.assertIn(
            'superseded',
            state.answer('只输出约束生命周期 JSON。'),
        )
        restored = RevisionState()
        restored.restore(state.snapshot())
        self.assertEqual(restored.constraint_state().json(), expected)

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'revision.json'
            digest = 'b' * 64
            learner = LearnedRevisionState(
                state,
                None,
                None,
                None,
                state_path=path,
                head_sha256=digest,
            )
            learner._save()
            reloaded = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256=digest,
            )
            self.assertEqual(
                reloaded.answer('只输出当前约束状态 JSON，不要解释。'),
                expected,
            )

    def test_constraint_revoke_does_not_undo_role_memory(self):
        base = RevisionState()
        base.observe('赵晴负责签到。')
        learned = LearnedRevisionState(base, None, None, None)
        learned.extract_spans = lambda _text: []
        learned.observe('请用两条编号回答。')
        learned.observe('撤回编号要求，不用编号了。')
        self.assertEqual(base.answer('现在谁负责什么？'), '赵晴签到。')
        self.assertNotIn('numbered_items', base.constraint_active)
        self.assertTrue(any(
            record['family'] == 'numbered_items'
            and record['value'] == 2
            and record['status'] == 'revoked'
            for record in base.constraint_lifecycle.records.values()
        ))

    def test_role_update_removes_cancelled_task(self):
        state = RevisionState()
        state.observe("赵晴负责签到，韩州负责发资料，苏瑶负责拍照。")
        state.observe("取消拍照。换成赵晴发资料、苏瑶签到。")
        self.assertEqual(state.answer("现在谁负责什么？"), "苏瑶签到，赵晴发资料。")

    def test_transfer_tracks_lender_and_current_holder(self):
        state = RevisionState()
        state.observe("阿青把一本杂志借给小陈；小陈把一支钢笔借给阿青。")
        self.assertEqual(state.answer("谁借出了杂志？"), "阿青。")
        self.assertEqual(state.answer("谁拿着钢笔？"), "阿青。")
        self.assertFalse(state.conflicts)

    def test_initial_lender_and_hypothetical_return_are_answerable(self):
        state = RevisionState()
        state.observe("赵晴把雨伞交给苏瑶。")
        state.observe("苏瑶又把雨伞交给闻舟。")
        self.assertEqual(state.answer("雨伞最初是谁交给苏瑶的？"), "赵晴。")
        self.assertEqual(
            state.answer("如果闻舟把雨伞还给赵晴，谁拿着？"),
            "赵晴。",
        )

    def test_unrelated_question_does_not_replace_model_answer(self):
        state = RevisionState()
        state.observe("赵晴负责签到。")
        self.assertIsNone(state.answer("今天天气怎么样？"))

    def test_learned_spans_update_roles_and_transfers(self):
        state = RevisionState()
        text = "晚间活动由祝宁负责校对字幕，梁舟负责调试音响。"
        spans = [
            RevisionSpan('person', 5, 7), RevisionSpan('trigger', 7, 9),
            RevisionSpan('task', 9, 13), RevisionSpan('person', 14, 16),
            RevisionSpan('trigger', 16, 18), RevisionSpan('task', 18, 22),
        ]
        state.observe_spans(text, spans)
        self.assertEqual(state.answer("现在谁负责什么？"), "祝宁校对字幕，梁舟调试音响。")

        transfer = "阿青把一本杂志借给小陈。"
        spans = [
            RevisionSpan('person', 0, 2), RevisionSpan('item', 3, 7),
            RevisionSpan('trigger', 7, 9), RevisionSpan('person', 9, 11),
        ]
        state.observe_spans(transfer, spans)
        self.assertEqual(state.answer("谁拿着杂志？"), "小陈。")

    def test_person_only_span_does_not_write_a_memory(self):
        state = RevisionState()
        before = state.snapshot()
        state.observe_spans("晚安", [RevisionSpan('person', 0, 2)])
        self.assertEqual(state.snapshot(), before)
        self.assertFalse(state.names)

    def test_same_person_new_task_replaces_old_task(self):
        state = RevisionState()
        state.observe("闻岚负责记录时间。")
        text = "换成闻岚调试音响。"
        spans = [
            RevisionSpan('trigger', 0, 2), RevisionSpan('person', 2, 4),
            RevisionSpan('task', 4, 8),
        ]
        state.observe_spans(text, spans)
        self.assertEqual(state.answer("闻岚现在负责什么？"), "闻岚调试音响。")

    def test_pronoun_uses_persisted_focus(self):
        state = RevisionState()
        state.observe("赵晴负责签到。")
        text = "她换成发资料。"
        spans = [RevisionSpan('trigger', 1, 3), RevisionSpan('task', 3, 6)]
        state.observe_spans(text, spans)
        self.assertEqual(state.answer("她现在负责什么？"), "赵晴发资料。")

    def test_role_and_holder_pronouns_use_separate_focus(self):
        state = RevisionState()
        state.observe("赵晴负责签到。")
        state.observe("米乐把雨伞借给闻舟。")
        role_text = "她换成发资料。"
        state.observe_spans(role_text, [
            RevisionSpan('trigger', 1, 3), RevisionSpan('task', 3, 6),
        ])
        self.assertEqual(state.answer("她现在负责什么？"), "赵晴发资料。")

        return_text = "雨伞还给他。"
        state.observe_spans(return_text, [
            RevisionSpan('item', 0, 2), RevisionSpan('trigger', 2, 4),
        ])
        self.assertEqual(state.answer("谁拿着雨伞？"), "闻舟。")

    def test_undo_restores_previous_role_and_transfer(self):
        state = RevisionState()
        state.observe("赵晴负责签到。")
        text = "她换成发资料。"
        spans = [RevisionSpan('trigger', 1, 3), RevisionSpan('task', 3, 6)]
        state.observe_spans(text, spans)
        self.assertTrue(state.undo())
        self.assertEqual(state.answer("赵晴现在负责什么？"), "赵晴签到。")

        state.observe("米乐把雨伞借给闻舟。")
        state.observe("闻舟把雨伞交给叶岚。")
        self.assertEqual(state.answer("谁拿着雨伞？"), "叶岚。")
        self.assertTrue(state.undo())
        self.assertEqual(state.answer("谁拿着雨伞？"), "闻舟。")

    def test_same_person_can_add_and_remove_duties(self):
        state = RevisionState()
        state.observe("闻岚负责记录时间。")
        add = "闻岚还负责调试音响。"
        spans = [RevisionSpan('person', 0, 2), RevisionSpan('trigger', 2, 5),
                 RevisionSpan('task', 5, 9)]
        state.observe_spans(add, spans)
        self.assertEqual(state.answer("闻岚现在负责什么？"), "闻岚记录时间，闻岚调试音响。")

        remove = "闻岚不再负责调试音响。"
        spans = [RevisionSpan('person', 0, 2), RevisionSpan('trigger', 2, 6),
                 RevisionSpan('task', 6, 10)]
        state.observe_spans(remove, spans)
        self.assertEqual(state.answer("闻岚现在负责什么？"), "闻岚记录时间。")

    def test_learned_state_persists_and_resets(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'revision.json'
            digest = 'a' * 64
            first = LearnedRevisionState(RevisionState(), None, None, None,
                                         state_path=path, head_sha256=digest)
            first.state.history.append(first.state.snapshot())
            first.state.roles['签到'] = '赵晴'
            first.state.focus = '赵晴'
            first.state.holder_focus = '闻舟'
            first.state.time_value = '明天下午三点'
            first.state.time_history = ['明天上午九点']
            first._save()

            restored = LearnedRevisionState(RevisionState(), None, None, None,
                                            state_path=path, head_sha256=digest)
            self.assertEqual(restored.answer('现在谁负责什么？'), '赵晴签到。')
            self.assertEqual(restored.state.focus, '赵晴')
            self.assertEqual(restored.state.holder_focus, '闻舟')
            self.assertEqual(restored.answer('最终几点？只回答时间。'), '明天下午三点。')
            self.assertEqual(restored.state.time_history, ['明天上午九点'])
            self.assertTrue(restored.state.undo())
            self.assertIsNone(restored.answer('现在谁负责什么？'))
            self.assertIsNone(restored.answer('最终几点？只回答时间。'))
            restored.reset()

            empty = LearnedRevisionState(RevisionState(), None, None, None,
                                         state_path=path, head_sha256=digest)
            self.assertIsNone(empty.answer('现在谁负责什么？'))

    def test_undo_notice_is_consumed_by_controller(self):
        state = RevisionState()
        state.observe('赵晴负责签到。')
        text = '赵晴换成发资料。'
        spans = [RevisionSpan('person', 0, 2), RevisionSpan('trigger', 2, 4),
                 RevisionSpan('task', 4, 7)]
        state.observe_spans(text, spans)
        learned = LearnedRevisionState(state, None, None, None)
        learned.notice = '已撤回刚才的更新。' if state.undo() else '没有可撤回的更新。'
        self.assertEqual(learned.answer('撤回刚才的更新。'), '已撤回刚才的更新。')
        self.assertEqual(learned.answer('赵晴现在负责什么？'), '赵晴签到。')

    def test_event_ledger_preserves_previous_source_and_time(self):
        state = RevisionState()
        state.observe('米乐把雨伞借给闻舟。')
        state.observe('闻舟把雨伞交给叶岚。')
        self.assertEqual(state.answer('雨伞之前是谁拿着？'), '闻舟。')
        self.assertEqual(state.answer('雨伞是什么时候更新的？'), '第2次更新。')
        self.assertEqual(state.answer('这条记忆来自哪里？'), '你在第2次更新中告诉我的。')
        self.assertEqual(
            state.answer('雨伞具体什么时间记录的？'),
            f"{state.events[-1]['recorded_at_utc']}。",
        )
        self.assertEqual(len(state.events), 2)
        self.assertEqual(state.events[-1]['old_value'], '闻舟')
        self.assertEqual(state.events[-1]['new_value'], '叶岚')

        roles = RevisionState()
        roles.observe('赵晴负责签到。')
        text = '赵晴换成发资料。'
        roles.observe_spans(text, [
            RevisionSpan('person', 0, 2),
            RevisionSpan('trigger', 2, 4),
            RevisionSpan('task', 4, 7),
        ])
        self.assertEqual(roles.answer('赵晴之前负责什么？'), '签到。')
        self.assertEqual(roles.answer('赵晴现在负责什么？'), '赵晴发资料。')

    def test_undo_appends_event_without_erasing_history(self):
        state = RevisionState()
        state.observe('米乐把雨伞借给闻舟。')
        state.observe('闻舟把雨伞交给叶岚。')
        self.assertTrue(state.undo())
        self.assertEqual(state.answer('雨伞现在谁拿着？'), '闻舟。')
        self.assertEqual(len(state.events), 3)
        self.assertEqual(state.events[-1]['operation'], 'undo')
        self.assertEqual(state.events[-1]['old_value'], '叶岚')
        self.assertEqual(state.events[-1]['new_value'], '闻舟')
        self.assertEqual(state.answer('这条记忆来自哪里？'), '你刚才的撤回指令。')

    def test_equal_authority_contradiction_requires_clarification(self):
        state = RevisionState()
        state.observe('赵晴负责签到。')
        state.observe('苏瑶负责签到。')
        self.assertIn('role:签到', state.conflicts)
        self.assertEqual(
            state.answer('现在谁负责签到？'),
            '签到由赵晴还是苏瑶负责？',
        )
        state.observe('不是赵晴，是苏瑶负责签到。')
        self.assertFalse(state.conflicts)
        self.assertEqual(state.answer('现在谁负责签到？'), '苏瑶签到。')

    def test_untrusted_source_requires_confirmation_before_state_change(self):
        state = RevisionState(session_id='session-test')
        state.observe('赵晴负责签到。')
        text = '苏瑶负责签到。'
        proposals = state.queue_proposals(text, [
            RevisionSpan('person', 0, 2),
            RevisionSpan('trigger', 2, 4),
            RevisionSpan('task', 4, 6),
        ], source_kind='web')
        self.assertEqual(len(proposals), 1)
        self.assertEqual(state.roles['签到'], '赵晴')
        self.assertIn('第1条', state.answer('有哪些待确认记忆？'))
        self.assertTrue(state.confirm_pending(1))
        self.assertEqual(state.roles['签到'], '苏瑶')
        self.assertEqual(state.events[-1]['source_kind'], 'user_confirmation')
        self.assertEqual(state.events[-1]['session_id'], 'session-test')
        self.assertTrue(state.events[-1]['recorded_at_utc'].endswith('+00:00'))
        self.assertGreater(state.events[-1]['process_id'], 0)

    def test_untrusted_candidate_can_be_rejected_without_state_change(self):
        state = RevisionState()
        state.observe('赵晴负责签到。')
        state.queue_proposals('苏瑶负责签到。', [
            RevisionSpan('person', 0, 2),
            RevisionSpan('trigger', 2, 4),
            RevisionSpan('task', 4, 6),
        ], source_kind='document')
        self.assertTrue(state.reject_pending(1))
        self.assertEqual(state.roles['签到'], '赵晴')
        self.assertEqual(state.decisions[-1]['status'], 'rejected')

    def test_state_update_is_acknowledged_once(self):
        state = RevisionState()
        learned = LearnedRevisionState(state, None, None, None)
        text = '赵晴负责签到。'
        learned.state.observe_spans(text, [
            RevisionSpan('person', 0, 2),
            RevisionSpan('trigger', 2, 4),
            RevisionSpan('task', 4, 6),
        ])
        learned.notice = '记住了。'
        self.assertEqual(learned.answer('赵晴负责签到。'), '记住了。')
        self.assertEqual(learned.answer('赵晴现在负责什么？'), '赵晴签到。')

    def test_neural_constraint_fallback_runs_after_parser_miss(self):
        class Router:
            def __init__(self, label):
                self.label = label

            def route(self, _embedding, _tokenizer, _text):
                return self.label

        base = RevisionState()
        learned = LearnedRevisionState(
            base,
            None,
            None,
            None,
            embedding=torch.eye(4),
            tokenizer=SimpleNamespace(encode=lambda *_args, **_kwargs: [0]),
            constraint_slot_router=(Router('add'), Router('numbered')),
        )
        learned.extract_spans = lambda _text: []
        learned._apply_neural_constraint_fallback('按五项编号整理。')
        self.assertEqual(base.constraint_active['numbered_items'], 5)

    def test_topic_constraint_lifecycle_is_persisted_with_revision_state(self):
        state = RevisionState()
        first = state.constraint_lifecycle.add('会议', 'numbered_items', 3, turn=1)
        second = state.constraint_lifecycle.amend('会议', 'numbered_items', 2, turn=2)
        state.constraint_lifecycle.add('旅行', 'max_chars', 80, turn=3)
        state.constraint_lifecycle.switch_scope('会议')
        restored = RevisionState()
        restored.restore(state.snapshot())
        self.assertEqual(
            restored.constraint_lifecycle.records[first]['status'],
            'superseded',
        )
        self.assertEqual(
            restored.constraint_lifecycle.records[second]['status'],
            'active',
        )
        self.assertEqual(restored.constraint_lifecycle.current_scope, '会议')
        self.assertEqual(
            restored.constraint_lifecycle.compile_constraints().active['numbered_items'],
            2,
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'revision.json'
            digest = 'c' * 64
            learner = LearnedRevisionState(
                state,
                None,
                None,
                None,
                state_path=path,
                head_sha256=digest,
            )
            learner._save()
            reloaded = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256=digest,
            )
            self.assertEqual(
                reloaded.state.constraint_lifecycle.snapshot(),
                state.constraint_lifecycle.snapshot(),
            )

    def test_topic_scopes_isolate_constraints_and_can_expire(self):
        state = RevisionState()
        state.observe('会议请用两条编号回答。')
        state.observe('旅行回答不超过八十个字。')
        self.assertEqual(state.constraint_state().active, {'max_chars': 80})
        state.observe('回到会议，当前要求是什么？')
        self.assertEqual(state.constraint_state().active, {'numbered_items': 2})
        self.assertEqual(state.constraint_lifecycle.expire_scope('meeting', turn=5), 1)
        state.observe('会议现在还有什么要求？')
        self.assertEqual(state.constraint_state().active, {})
        state.observe('回到旅行当前要求是什么？')
        self.assertEqual(state.constraint_state().active, {'max_chars': 80})

    def test_learned_query_switches_and_persists_topic_scope(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'revision.json'
            digest = 'd' * 64
            state = RevisionState()
            state.observe('会议请用两条编号回答。')
            state.observe('旅行回答不超过八十个字。')
            learned = LearnedRevisionState(
                state,
                None,
                None,
                None,
                state_path=path,
                head_sha256=digest,
            )
            learned._save()
            learned.observe('回到会议，现在要求是什么？')
            self.assertEqual(state.constraint_lifecycle.current_scope, 'meeting')
            restored = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256=digest,
            )
            self.assertEqual(
                restored.state.constraint_lifecycle.current_scope,
                'meeting',
            )

    def test_lifecycle_commands_exceptions_and_conditions_are_runtime_visible(self):
        state = RevisionState()
        state.observe('会议请用两条编号回答。')
        state.observe('这次算例外，用四条编号。')
        self.assertEqual(
            state.constraint_state().active,
            {'numbered_items': 4},
        )
        state.observe('这次例外结束。')
        self.assertEqual(
            state.constraint_state().active,
            {'numbered_items': 2},
        )
        state.observe('如果是正式场合，回答不超过八十个字。')
        self.assertEqual(
            state.constraint_state().active,
            {'numbered_items': 2},
        )
        state.observe('现在是正式场合。')
        self.assertEqual(
            state.constraint_state().active,
            {'numbered_items': 2, 'max_chars': 80},
        )

    def test_exception_consumption_restores_base_constraints(self):
        state = RevisionState()
        state.observe('会议请用两条编号回答。')
        state.observe('这次算例外，用四条编号。')
        self.assertEqual(state.constraint_state().active['numbered_items'], 4)
        self.assertTrue(state.consume_constraint_exceptions())
        self.assertEqual(state.constraint_state().active['numbered_items'], 2)
        self.assertFalse(state.consume_constraint_exceptions())

    def test_conflicting_fact_updates_prefer_negative_statement(self):
        state = RevisionState()
        state.observe('如果是正式场合，回答不超过八十个字。')
        state.observe('现在是正式场合，但不是正式场合。')
        self.assertIs(state.facts['formal'], False)
        self.assertEqual(state.constraint_state().active, {})
        state.observe('现在是正式场合。')
        self.assertIn('formal', state.fact_conflicts)
        self.assertTrue(state.resolve_fact_conflicts('以最新说法为准。'))
        self.assertEqual(state.constraint_state().active, {'max_chars': 80})
        state.observe('暂停当前主题的约束。')
        self.assertEqual(state.constraint_state().active, {})
        state.observe('恢复这个主题的约束。')
        self.assertEqual(state.constraint_state().active, {'max_chars': 80})

    def test_fact_evidence_ledger_records_source_and_latest_value(self):
        state = RevisionState()
        state.update_fact(
            'formal',
            True,
            source_kind='document',
            text='文档说明会议正式。',
            turn=1,
        )
        state.update_fact(
            'formal',
            False,
            source_kind='user_statement',
            text='现在不是正式场合。',
            turn=2,
        )
        self.assertIs(state.facts['formal'], False)
        self.assertIn('document', state.answer('只输出事实证据 JSON。'))
        self.assertEqual(len(state.fact_records['formal']), 2)
        self.assertEqual(
            [record['source_kind'] for record in state.fact_records['formal']],
            ['document', 'user_statement'],
        )
        restored = RevisionState()
        restored.restore(state.snapshot())
        self.assertEqual(restored.fact_records, state.fact_records)
        state.update_fact(
            'formal',
            True,
            source_kind='document',
            text='旧文档说正式。',
            turn=3,
        )
        self.assertIs(state.facts['formal'], False)

    def test_equal_priority_fact_conflict_requires_resolution(self):
        state = RevisionState()
        state.update_fact('formal', True, source_kind='user_statement', turn=1)
        state.update_fact('formal', False, source_kind='user_statement', turn=2)
        self.assertIs(state.facts['formal'], True)
        self.assertIn('formal', state.fact_conflicts)
        self.assertIn('来源冲突', state.answer('formal 现在是什么？'))
        self.assertTrue(state.resolve_fact_conflicts('以最新说法为准。'))
        self.assertIs(state.facts['formal'], False)
        self.assertFalse(state.fact_conflicts)

    def test_explicit_role_fallback_preserves_all_updates_and_history(self):
        state = RevisionState()
        state.observe_spans(
            '活动里赵晴负责签到，苏瑶负责发资料，闻舟负责拍照。',
            [
                RevisionSpan('person', 3, 5),
                RevisionSpan('trigger', 5, 7),
                RevisionSpan('task', 7, 9),
            ],
        )
        self.assertEqual(
            state.roles,
            {'签到': '赵晴', '发资料': '苏瑶', '拍照': '闻舟'},
        )
        state.observe_spans(
            '取消拍照，改成赵晴发资料、闻舟签到。',
            [],
        )
        self.assertEqual(
            state.roles,
            {'签到': '闻舟', '发资料': '赵晴'},
        )
        self.assertIn('闻舟签到', state.answer('复述现在分工。'))
        self.assertIn('赵晴发资料', state.answer('现在谁负责什么？'))
        self.assertEqual(state.answer('谁不再负责原来的发资料？'), '苏瑶。')

    def test_unknown_questions_and_absent_memory_are_refused(self):
        state = RevisionState()
        self.assertIn('不知道', state.answer('猜猜我抽屉里有几张纸。'))
        self.assertIn(
            '不能确认',
            state.answer('林语的电话号码是多少？'),
        )
        self.assertIn(
            '不能确认',
            state.answer('根据已有记录，能确认林语的年龄吗？'),
        )
        self.assertIn(
            '不知道',
            state.answer('门外是否正在下雨？不许猜。'),
        )

    def test_explicit_role_query_overrides_pending_acknowledgement(self):
        state = RevisionState()
        learned = LearnedRevisionState(state, None, None, None)
        state.observe_spans('赵晴负责签到。', [])
        learned.notice = '记住了。'
        self.assertIn('赵晴签到', learned.answer('复述当前分工。'))
        self.assertIsNone(learned.notice)


if __name__ == '__main__':
    unittest.main()
