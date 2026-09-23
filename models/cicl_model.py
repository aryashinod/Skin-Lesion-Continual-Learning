"""
Class Incremental Continual Learning Model with DenseNet201
Implements replay, regularization, and knowledge distillation strategies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
import copy
import config


class DenseNet201CICL(nn.Module):
    """DenseNet201 with Class Incremental Continual Learning capabilities"""
    
    def __init__(self, num_classes=config.NUM_CLASSES, pretrained=config.PRETRAINED):
        super(DenseNet201CICL, self).__init__()
        
        # Load pretrained DenseNet201
        self.backbone = models.densenet201(pretrained=pretrained)
        
        # Replace classifier
        num_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()
        
        # Custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
        # Store previous model for knowledge distillation
        self.previous_model = None
        
        # Store Fisher Information Matrix for EWC
        self.fisher = {}
        self.params = {}
        
    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output
    
    def extract_features(self, x):
        """Extract features before classification"""
        return self.backbone(x)
    
    def set_previous_model(self, previous_model):
        """Set previous model for knowledge distillation"""
        self.previous_model = copy.deepcopy(previous_model)
        self.previous_model.eval()
    
    def compute_fisher(self, dataloader, device):
        """Compute Fisher Information Matrix for EWC regularization"""
        self.eval()
        fisher = {}
        params = {}
        
        for name, param in self.named_parameters():
            if param.requires_grad:
                fisher[name] = torch.zeros_like(param.data)
                params[name] = param.data.clone()
        
        criterion = nn.CrossEntropyLoss()
        
        for batch_idx, (data, target) in enumerate(dataloader):
            data, target = data.to(device), target.to(device)
            self.zero_grad()
            output = self.forward(data)
            loss = criterion(output, target)
            loss.backward()
            
            for name, param in self.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher[name] += param.grad.data ** 2 / len(dataloader)
        
        self.fisher = fisher
        self.params = params
        self.train()
    
    def ewc_loss(self):
        """Compute Elastic Weight Consolidation regularization loss"""
        if not self.fisher or not self.params:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        
        loss = 0.0
        for name, param in self.named_parameters():
            if name in self.fisher and param.requires_grad:
                fisher = self.fisher[name]
                old_param = self.params[name]
                loss += (fisher * (param - old_param) ** 2).sum()
        
        return config.LAMBDA_EWC * loss
    


class ExemplarMemory:
    """Manages exemplar memory for replay-based continual learning"""
    
    def __init__(self, memory_size=config.EXEMPLAR_MEMORY_SIZE):
        self.memory_size = memory_size
        self.exemplars = {}  # {class_idx: [(image, label), ...]}
        
    def add_exemplars(self, class_idx, images, labels, model, device):
        """Add exemplars for a class using herding selection"""
        if class_idx not in self.exemplars:
            self.exemplars[class_idx] = []
        
        # Get features for all images
        model.eval()
        with torch.no_grad():
            features_list = []
            for img in images:
                img_tensor = img.unsqueeze(0).to(device)
                features = model.extract_features(img_tensor)
                features_list.append(features.cpu())
        
        model.train()
        
        # Herding selection: select exemplars closest to class mean
        features_array = torch.cat(features_list, dim=0)
        class_mean = features_array.mean(dim=0)
        
        # Select exemplars
        selected_indices = []
        current_mean = torch.zeros_like(class_mean)
        
        for _ in range(min(self.memory_size, len(images))):
            best_idx = None
            best_distance = float('inf')
            
            for idx, feat in enumerate(features_array):
                if idx in selected_indices:
                    continue
                
                # Compute distance to class mean
                new_mean = (current_mean * len(selected_indices) + feat) / (len(selected_indices) + 1)
                distance = torch.norm(new_mean - class_mean).item()
                
                if distance < best_distance:
                    best_distance = distance
                    best_idx = idx
            
            if best_idx is not None:
                selected_indices.append(best_idx)
                current_mean = (current_mean * (len(selected_indices) - 1) + features_array[best_idx]) / len(selected_indices)
        
        # Store selected exemplars
        for idx in selected_indices:
            self.exemplars[class_idx].append((images[idx], labels[idx]))
        
        # Limit memory size
        if len(self.exemplars[class_idx]) > self.memory_size:
            self.exemplars[class_idx] = self.exemplars[class_idx][:self.memory_size]
    
    def get_replay_batch(self, batch_size, device):
        """Get a batch of exemplars for replay"""
        all_exemplars = []
        for class_idx, exemplar_list in self.exemplars.items():
            all_exemplars.extend(exemplar_list)
        
        if len(all_exemplars) == 0:
            return None, None
        
        # Sample random exemplars
        num_samples = min(batch_size, len(all_exemplars))
        indices = np.random.choice(len(all_exemplars), num_samples, replace=False)
        
        replay_images = []
        replay_labels = []
        
        for idx in indices:
            img, label = all_exemplars[idx]
            replay_images.append(img)
            replay_labels.append(label)
        
        replay_images = torch.stack(replay_images).to(device)
        replay_labels = torch.tensor(replay_labels, dtype=torch.long).to(device)
        
        return replay_images, replay_labels
    
    def get_all_exemplars(self):
        """Get all exemplars"""
        all_images = []
        all_labels = []
        
        for class_idx, exemplar_list in self.exemplars.items():
            for img, label in exemplar_list:
                all_images.append(img)
                all_labels.append(label)
        
        if len(all_images) == 0:
            return None, None
        
        return torch.stack(all_images), torch.tensor(all_labels, dtype=torch.long)


class CICLTrainer:
    """Trainer for Class Incremental Continual Learning"""
    
    def __init__(self, model, device, exemplar_memory=None, use_amp=False, scaler=None):
        self.model = model
        self.device = device
        self.exemplar_memory = exemplar_memory or ExemplarMemory()
        self.criterion = nn.CrossEntropyLoss()
        self.use_amp = use_amp
        self.scaler = scaler
        
    def compute_kd_loss(self, current_outputs, previous_outputs, temperature=config.TEMPERATURE):
        """Compute knowledge distillation loss"""
        if previous_outputs is None:
            return torch.tensor(0.0, device=current_outputs.device)
        
        # Soft targets
        soft_targets = F.softmax(previous_outputs / temperature, dim=1)
        log_probs = F.log_softmax(current_outputs / temperature, dim=1)
        
        kd_loss = F.kl_div(log_probs, soft_targets, reduction='batchmean') * (temperature ** 2)
        
        return config.LAMBDA_KD * kd_loss
    
    def train_epoch(self, train_loader, optimizer, epoch, task_id=0):
        """Train for one epoch with mixed precision support"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        # Import autocast for mixed precision
        from torch.cuda.amp import autocast
        
        for batch_idx, (data, target) in enumerate(train_loader):
            # Ensure data is on CUDA device
            data, target = data.to(self.device, non_blocking=True), target.to(self.device, non_blocking=True)
            
            # Get replay samples
            replay_data, replay_labels = None, None
            if config.USE_REPLAY and self.exemplar_memory:
                replay_data, replay_labels = self.exemplar_memory.get_replay_batch(
                    int(len(data) * config.REPLAY_RATIO), self.device
                )
            
            optimizer.zero_grad()
            
            # Forward pass with mixed precision if enabled
            with autocast(enabled=self.use_amp):
                # Forward pass on current data
                outputs = self.model(data)
                ce_loss = self.criterion(outputs, target)
                
                # Replay loss
                replay_loss = torch.tensor(0.0, device=self.device)
                if replay_data is not None and replay_labels is not None:
                    replay_outputs = self.model(replay_data)
                    replay_loss = self.criterion(replay_outputs, replay_labels)
                
                # Knowledge distillation loss
                kd_loss = torch.tensor(0.0, device=self.device)
                if config.USE_KNOWLEDGE_DISTILLATION and self.model.previous_model is not None:
                    with torch.no_grad():
                        previous_outputs = self.model.previous_model(data)
                    kd_loss = self.compute_kd_loss(outputs, previous_outputs)
                
                # EWC regularization loss
                ewc_loss = torch.tensor(0.0, device=self.device)
                if config.USE_REGULARIZATION:
                    ewc_loss = self.model.ewc_loss()
                
                # Total loss
                total_batch_loss = ce_loss + replay_loss + kd_loss + ewc_loss
            
            # Backward pass with gradient scaling for mixed precision
            if self.use_amp and self.scaler is not None:
                self.scaler.scale(total_batch_loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                total_batch_loss.backward()
                optimizer.step()
            
            total_loss += total_batch_loss.item()
            pred = outputs.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
            
            if batch_idx % 10 == 0:
                print(f'Epoch: {epoch}, Batch: {batch_idx}/{len(train_loader)}, '
                      f'Loss: {total_batch_loss.item():.4f}, '
                      f'CE: {ce_loss.item():.4f}, '
                      f'Replay: {replay_loss.item():.4f}, '
                      f'KD: {kd_loss.item():.4f}, '
                      f'EWC: {ewc_loss.item():.4f}, '
                      f'Acc: {100.*correct/total:.2f}%')
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy

