"""Checkpoint selection only; no trained weights or dataset needed."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from sqomr.utils.inference import parse_checkpoint_arg


class CheckpointSelectionTests(TestCase):
  def setUp(self):
    self.tmp = TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.wandb_dir = Path(self.tmp.name)
    self.checkpoints = self.wandb_dir / 'files' / 'checkpoints'
    self.checkpoints.mkdir(parents=True)

  def touch(self, *names):
    for name in names:
      (self.checkpoints / name).touch()

  def test_latest_ignores_aliases_and_non_iteration_files(self):
    self.touch('iter9_loss0.5.pt', 'iter10_loss0.4_acc0.8.pt',
               'best.pt', 'last.pt', 'iterbad.pt', 'iter999wrong.pt',
               'notes.pt', 'iter100.pt.bak')
    (self.checkpoints / 'iter200.pt').mkdir()
    self.assertEqual(parse_checkpoint_arg(self.wandb_dir),
                     (self.checkpoints / 'iter10_loss0.4_acc0.8.pt', 10))

  def test_latest_accepts_iterations_without_validation_loss(self):
    self.touch('iter9_loss0.5_acc0.1.pt', 'iter10_omrned0.2.pt',
               'iter11.pt')
    self.assertEqual(parse_checkpoint_arg(self.wandb_dir),
                     (self.checkpoints / 'iter11.pt', 11))

  def test_latest_when_only_alias_exists(self):
    self.touch('best.pt')
    with self.assertRaisesRegex(ValueError, 'No iteration checkpoints'):
      parse_checkpoint_arg(self.wandb_dir)

  def test_last_prefers_last_alias(self):
    self.touch('iter12_loss0.4.pt', 'best.pt', 'last.pt')
    self.assertEqual(parse_checkpoint_arg(self.wandb_dir, 'last'),
                     (self.checkpoints / 'last.pt', 'last'))

  def test_last_falls_back_to_latest(self):
    self.touch('iter12.pt', 'best.pt')
    self.assertEqual(parse_checkpoint_arg(self.wandb_dir, 'last'),
                     (self.checkpoints / 'iter12.pt', 12))

  def test_best_prefers_best_alias(self):
    self.touch('iter12_loss0.4.pt', 'best.pt', 'last.pt')
    self.assertEqual(parse_checkpoint_arg(self.wandb_dir, 'best'),
                     (self.checkpoints / 'best.pt', 'best'))

  def test_explicit_iteration_accepts_all_trainer_filename_forms(self):
    self.touch('iter1_loss0.4_acc0.7_omrned0.6.pt', 'iter2_omrned0.1.pt',
               'iter3.pt', 'iter30.pt')
    for step, filename in [
        (1, 'iter1_loss0.4_acc0.7_omrned0.6.pt'),
        (2, 'iter2_omrned0.1.pt'),
        (3, 'iter3.pt'),
    ]:
      for arg in (step, str(step)):
        with self.subTest(checkpoint=arg):
          self.assertEqual(parse_checkpoint_arg(self.wandb_dir, arg),
                           (self.checkpoints / filename, step))

  def test_missing_explicit_iteration(self):
    self.touch('iter30.pt')
    with self.assertRaisesRegex(ValueError, 'Checkpoint iter3 not found'):
      parse_checkpoint_arg(self.wandb_dir, 3)

  def test_ambiguous_explicit_iteration(self):
    self.touch('iter7_loss0.4.pt', 'iter7.pt')
    with self.assertRaisesRegex(ValueError, 'Multiple checkpoints'):
      parse_checkpoint_arg(self.wandb_dir, 7)
