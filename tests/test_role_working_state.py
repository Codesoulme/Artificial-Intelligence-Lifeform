import unittest

import torch

from spora.research_role_working_state import RoleWorkingState, role_clauses, role_positions
from spora.research_role_transactions import (
    RoleUpdateIntent, RoleWritePolicy, WAIT_FOR_BOTH, authorized_roles, batch_wait_directive,
    complete_role_writes, rank_role_spans,
)
from spora.research_role_span_evidence import verified_role_span
from spora.research_ttt_ntp import LowRankFastWeight


class RoleWorkingStateTests(unittest.TestCase):
    def test_update_preserves_unmentioned_tensor(self):
        keys = torch.eye(2)
        before = LowRankFastWeight(keys, keys.clone())
        retained = LowRankFastWeight(keys, keys * 2.)
        revised = LowRankFastWeight(keys, keys * 3.)
        state = RoleWorkingState().update({'排练': retained, '演出': before})
        updated = state.update({'演出': revised})
        self.assertIs(dict(updated.entries)['排练'], retained)
        self.assertIs(dict(updated.entries)['演出'], revised)
        self.assertIs(dict(state.entries)['演出'], before)

    def test_explicit_roles_own_their_locations_across_commas(self):
        text = '排练在云桥馆，演出这项，改到灯花厅。明天商议。'
        scope = role_clauses(text, ('排练', '演出'))
        first, second = text.index('云桥馆'), text.index('灯花厅')
        self.assertGreater(int(scope['排练'][first]), 0)
        self.assertEqual(int(scope['演出'][first]), 0)
        self.assertGreater(int(scope['演出'][second]), 0)
        self.assertEqual(int(scope['排练'][second]), 0)
        self.assertTrue(all(int(x[text.index('明天')]) == 0 for x in scope.values()))

    def test_shared_clause_and_missing_action(self):
        roles = ('集合', '拍照')
        both = '集合和拍照一起改到月白台。'
        scope = role_clauses(both, roles)
        self.assertTrue(all(int(weight[both.index('月白台')]) > 0 for weight in scope.values()))
        unlabeled = '那就换到月白台。'
        self.assertTrue(all(not scope.any() for scope in role_clauses(unlabeled, roles).values()))
        self.assertFalse(role_positions(unlabeled, roles[0]).any())

    def test_incomplete_pair_preserves_both_tensors(self):
        matrix = torch.eye(2)
        current = LowRankFastWeight(matrix, matrix.clone())
        new = LowRankFastWeight(matrix, matrix * 2.)
        state = RoleWorkingState().update({'彩排': current, '演出': current})
        updates = complete_role_writes(('彩排', '演出'), {'演出': new})
        self.assertEqual(updates, {})
        self.assertIs(dict(state.update(updates).entries)['演出'], current)
        both = complete_role_writes(('彩排', '演出'), {'彩排': new, '演出': new})
        self.assertIs(dict(state.update(both).entries)['演出'], new)

    def test_event_scores_follow_role_order_and_mask_missing_roles(self):
        head = RoleUpdateIntent(4)
        turn = torch.arange(8).float()[None]
        roles = torch.arange(8).float().view(1, 2, 4)
        present = torch.tensor([[True, False]])
        forward = head(turn, roles, present)
        reverse = head(turn, roles.flip(1), present.flip(1))
        torch.testing.assert_close(forward, reverse[:, [0, 2, 1, 3]])
        self.assertTrue(torch.isneginf(forward[0, 2:]).all())

    def test_reranking_uses_the_current_value_only_when_the_turn_changes_it(self):
        options = [('南松馆', 3.), ('青河厅', 2.)]
        update = '演出从南松馆改到青河厅。'
        self.assertEqual(rank_role_spans(options, update, '南松馆', penalty=2.)[0][0], '青河厅')
        self.assertEqual(rank_role_spans(options, update, '青河厅', penalty=2.)[0][0], '南松馆')
        self.assertEqual(rank_role_spans(options, '依旧在南松馆。', '南松馆', penalty=2.), options)

    def test_evidence_can_hold_a_pair_after_event_authorization(self):
        authorized = ('取样', '验收')
        accepted = {'取样': verified_role_span('茶山亭', .94, .8)}
        self.assertIsNone(verified_role_span('留待通知', .22, .8))
        self.assertIsNone(verified_role_span(None, .99, .8))
        self.assertEqual({}, complete_role_writes(authorized, accepted))
        accepted['验收'] = verified_role_span('青池楼', .84, .8)
        self.assertEqual(accepted, complete_role_writes(authorized, accepted))

    def test_explicit_batch_wait_never_commits_available_values(self):
        roles = ('取样', '验收')
        proposed = {'取样': '南石台', '验收': '北桥'}
        self.assertEqual({}, complete_role_writes(authorized_roles(roles, WAIT_FOR_BOTH), proposed))
        self.assertEqual({'取样': '南石台'}, complete_role_writes(authorized_roles(roles, 1), proposed))
        self.assertEqual(proposed, complete_role_writes(authorized_roles(roles, 3), proposed))

    def test_explicit_batch_wait_requires_both_role_scopes(self):
        policy = RoleWritePolicy(4)
        turn, roles = torch.randn(2, 8), torch.randn(2, 2, 4)
        present = torch.tensor([[True, False], [True, True]])
        scores = policy(turn, roles, present)
        self.assertTrue(torch.isneginf(scores[0, WAIT_FOR_BOTH]))
        self.assertTrue(torch.isfinite(scores[1, WAIT_FOR_BOTH]))
        torch.testing.assert_close(scores, policy(turn, roles.flip(1), present.flip(1))[:, [0, 2, 1, 3, 4]])

    def test_batch_wait_directive_respects_authorization_and_quotes(self):
        self.assertTrue(batch_wait_directive('取样改到月池台。等两个地址都确定以后再登记。'))
        self.assertTrue(batch_wait_directive('先都搁着，另一项没确认前不入档。'))
        self.assertFalse(batch_wait_directive('不用等两项齐了再登记。取样允许先提交。'))
        self.assertFalse(batch_wait_directive('请翻译「两项齐了再写入」。'))
        self.assertFalse(batch_wait_directive('只修改取样，验收仍在旧址。'))
