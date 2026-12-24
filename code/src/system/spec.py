from collections import defaultdict
from itertools import islice
from math import ceil
import random
import time
import numpy as np
from jittor import optim
from typing import Dict, List, Optional
from tqdm import tqdm

import jittor as jt
import os

from ..data.asset import Asset
from ..data.dataset import PCDatasetModule
from ..model.spec import ModelSpec

def _get_item(x):
    if isinstance(x, jt.Var):
        return x.item()
    return x

def get_optimizer(optimizer_config, model):
    __target__ = optimizer_config.pop('__target__')
    MAPPING = {
        'sgd': optim.SGD,
        'adam': optim.Adam,
    }
    if __target__ not in MAPPING:
        raise ValueError(f"unsupported optimizer: {__target__}")
    OptimizerClass = MAPPING[__target__]
    parameters = getattr(model, 'optimizer_parameters', model.parameters)()
    optimizer = OptimizerClass(parameters, **optimizer_config)
    return optimizer

class DummyWriter():
    
    def __init__(self):
        pass
    
    def write(self, batch, prediction: List[Dict], dataset_module: Optional[PCDatasetModule]=None):
        pass

class DummySystem():
    
    def __init__(
        self,
        dataset_module: PCDatasetModule,
        model: ModelSpec,
        loss_config=None,
        optimizer_config=None,
        trainer_config=None,
        writer: Optional[DummyWriter]=None,
        
        ckpt_save_dir: str="experiments",
        ckpt_save_name: str="checkpoint",
    ):
        self.dataset_module = dataset_module
        self.model = model
        self.loss_config = loss_config
        self.ckpt_save_dir = ckpt_save_dir
        self.ckpt_save_name = ckpt_save_name
        self.writer = writer
        if trainer_config is None:
            trainer_config = {}
        self.epochs = trainer_config.get('epochs', 1)
        self.accumulation_steps = trainer_config.get('accumulation_steps', 1)
        if not isinstance(self.accumulation_steps, int) or self.accumulation_steps < 1:
            raise ValueError('accumulation_steps must be a positive integer')
        self.resume_from = trainer_config.get('resume_from')
        self.save_state = trainer_config.get('save_state', False)
        self.seed = jt.get_seed()
        self.updates = 0
        self.quick_every = trainer_config.get('quick_every', 0)
        self.best_score = -float('inf')
        self.patience = trainer_config.get('patience', 0)
        self.min_delta = trainer_config.get('min_delta', 0.0)
        self.stale_checks = 0
        
        if optimizer_config is not None and model is not None:
            self.optimizer = get_optimizer(optimizer_config, model)
        else:
            self.optimizer = None
        
        self._validation_loss = defaultdict(list)
    
    def forward(self, batch, validate: bool=False): # return loss sum
        loss_dict = self.model.training_step(batch)
        assert isinstance(loss_dict, dict), "loss_dict must be a dict containing loss/metrics"
        assert self.loss_config is not None, "do not have loss_confing"
        loss_sum = 0.
        if validate:
            assets: List[Asset] = [a for a in batch['asset']]
            cls = assets[0].cls # guaranteed to be the same cls in dataloader
            for name in loss_dict:
                assert name in self.loss_config, f'unspecified loss {name}'
                self._validation_loss[f"val/{cls}_{name}"].append(_get_item(loss_dict[name]))
                loss_sum += self.loss_config[name] * loss_dict[name]
            self._validation_loss[f"val/{cls}_loss_sum"].append(_get_item(loss_sum))
            # TODO: log
            # self.log('val/loss_sum', loss_sum, prog_bar=True, logger=True, sync_dist=True, batch_size=len(assets))
        else:
            for name in loss_dict:
                assert name in self.loss_config, f"unspecified loss name: `{name}`"
                if self.loss_config[name] > 0:
                    loss_sum += self.loss_config[name] * loss_dict[name]
            loss_dict['loss_sum'] = loss_sum
            # TODO: log
            # # add train prefix to loss_dict
            # prefixed_loss_dict = {f"train/{k}": v for k, v in loss_dict.items()}
            # d = dict(sorted(prefixed_loss_dict.items()))
        if not isinstance(loss_sum, jt.Var):
            return jt.array(loss_sum)
        return loss_sum
    
    def on_train_epoch_start(self):
        pass
    
    def on_train_batch_start(self):
        pass
    
    def training_step(self, batch):
        return self.forward(batch, validate=False)
    
    def on_train_batch_end(self):
        pass
    
    def on_train_epoch_end(self):
        pass
    
    def on_validation_epoch_start(self):
        self._validation_loss = defaultdict(list)
    
    def on_validation_batch_start(self):
        pass
    
    def validation_step(self, batch):
        assert self.loss_config is not None, "do not have loss_confing"
        return self.forward(batch, validate=True)
    
    def on_validation_batch_end(self):
        pass
    
    def on_validation_epoch_end(self):
        pass
    
    def on_before_optimizer_step(self, optimizer):
        pass
    
    def on_predict_epoch_start(self):
        pass
    
    def on_predict_batch_start(self):
        pass
    
    def predict_step(self, batch, batch_idx, dataloader_idx=None):
        return self.model.predict_step(batch)
    
    def on_predict_batch_end(self):
        pass
    
    def on_predict_epoch_end(self):
        pass
    
    def _save_state(self, epoch):
        data = self.dataset_module.train_datapath
        state = {
            'epoch': epoch, 'updates': self.updates, 'seed': self.seed,
            'best_score': self.best_score, 'stale_checks': self.stale_checks,
            'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
            'python': random.getstate(), 'numpy': np.random.get_state(),
            'perms': getattr(data, 'perms', None),
            'current_bias': getattr(data, 'current_bias', None),
        }
        path = os.path.join(self.ckpt_save_dir, 'training_state.pkl')
        jt.save(state, path + '.tmp')
        os.replace(path + '.tmp', path)

    def _restore_state(self):
        state = jt.load(self.resume_from)
        trainable = [p for p in self.model.parameters() if not p.is_stop_grad()]
        self.model.load_parameters(state['model'])
        # Jittor recursively stops gradients even on saved params it later ignores.
        # Keep the live parameter bindings and restore only optimizer state.
        for group in state['optimizer']['defaults']['param_groups']:
            group.pop('params', None)
        self.optimizer.load_state_dict(state['optimizer'])
        if not trainable or any(p.is_stop_grad() for p in trainable):
            raise RuntimeError('Checkpoint restore disabled model gradients')
        self.stale_checks = state.get('stale_checks', 0)
        self.updates = state['updates']
        self.seed = state['seed']
        self.best_score = state['best_score']
        data = self.dataset_module.train_datapath
        if state['perms'] is not None:
            data.perms = state['perms']
            data.current_bias = state['current_bias']
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        return state['epoch'] + 1

    def _update(self, batches):
        sizes = [batch['pc_noisy'].shape[0] for batch in batches]
        total = sum(sizes)
        self.optimizer.zero_grad()
        mean_loss = 0.
        for batch, size in zip(batches, sizes):
            self.on_train_batch_start()
            loss = self.training_step(batch)
            weight = size / total
            self.optimizer.backward(loss * weight if weight != 1 else loss)
            mean_loss += _get_item(loss) * weight
        # Jittor increments n_step per backward. Adam bias correction counts updates.
        self.optimizer.n_step = self.updates + 1
        self.on_before_optimizer_step(self.optimizer)
        self.optimizer.step()
        self.updates += 1
        self.on_train_batch_end()
        return mean_loss

    def quick_validate(self, epoch):
        raise NotImplementedError('This system does not support quick validation')

    def train(self):
        assert self.optimizer is not None, "optimizer is None, cannot train"
        self.model.set_predict(False)
        start_epoch = self._restore_state() if self.resume_from else 0
        for epoch in range(start_epoch, self.epochs):
            started = time.perf_counter()
            if self.save_state or self.resume_from:
                # Recreate the dropout and worker streams at epoch boundaries.
                jt.set_seed(self.seed + epoch)
            self.model.train()
            self.on_train_epoch_start()
            train_dataloader = self.dataset_module.train_dataloader()
            assert train_dataloader is not None, "train_dataloader is None"
            pbar = tqdm(train_dataloader, total=ceil(len(train_dataloader) / train_dataloader.batch_size)) # type: ignore
            iterator = iter(pbar)
            while batches := list(islice(iterator, self.accumulation_steps)):
                loss = self._update(batches)
                pbar.set_description(f"Epoch {epoch}, Loss: {loss}")
            self.on_train_epoch_end()
            
            self.model.eval()
            validate_dataloader = self.dataset_module.validate_dataloader()
            if validate_dataloader is not None:
                self.on_validation_epoch_start()
                if isinstance(validate_dataloader, dict):
                    for name, dataloader in validate_dataloader.items():
                        pbar = tqdm(dataloader, total=len(dataloader)//dataloader.batch_size)
                        for batch in pbar:
                            self.on_validation_batch_start()
                            loss = self.validation_step(batch)
                            pbar.set_description(f"Epoch {epoch}, Validate {name}, Loss: {_get_item(loss)}")
                            self.on_validation_batch_end()
                else:
                    pbar = tqdm(validate_dataloader, total=len(validate_dataloader)//validate_dataloader.batch_size)
                    for batch in pbar:
                        self.on_validation_batch_start()
                        loss = self.validation_step(batch)
                        pbar.set_description(f"Epoch {epoch}, Validate, Loss: {_get_item(loss)}")
                        self.on_validation_batch_end()
                self.on_validation_epoch_end()
            
            checkpoint_path = os.path.join(self.ckpt_save_dir, f'{self.ckpt_save_name}_{epoch}.pkl')
            os.makedirs(self.ckpt_save_dir, exist_ok=True)
            self.model.save(checkpoint_path)
            if self.quick_every and ((epoch + 1) % self.quick_every == 0 or epoch + 1 == self.epochs):
                score = self.quick_validate(epoch)
                if score - self.best_score < self.min_delta:
                    self.stale_checks += 1
                else:
                    self.stale_checks = 0
                if score > self.best_score:
                    self.best_score = score
                    self.model.save(os.path.join(self.ckpt_save_dir, 'best.pkl'))
            if self.save_state:
                self._save_state(epoch)
            print(f'epoch={epoch} updates={self.updates} seconds={time.perf_counter()-started:.3f}', flush=True)
    
            if self.patience and self.stale_checks >= self.patience:
                print(f'Early stopping after epoch {epoch + 1}', flush=True)
                break

    def predict(self):
        # only iterate once
        self.model.set_predict(True)
        self.model.eval()
        self.on_predict_epoch_start()
        predict_dataloader = self.dataset_module.predict_dataloader()
        assert predict_dataloader is not None, "predict_dataloader is None"
        if not isinstance(predict_dataloader, dict):
            predict_dataloader = {"predict": predict_dataloader}
        for dataloader_name, dataloader in predict_dataloader.items():
            pbar = tqdm(dataloader, total=len(dataloader)//dataloader.batch_size) # type: ignore
            for batch_idx, batch in enumerate(pbar):
                self.on_predict_batch_start()
                output = self.predict_step(batch, batch_idx)
                if self.writer is not None:
                    self.writer.write(batch, output, dataset_module=self.dataset_module)
                pbar.set_description(f"Predicting {dataloader_name}, Batch {batch_idx}")
