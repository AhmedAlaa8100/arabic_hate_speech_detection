"""
Model definition for Arabic Hate Speech Detection using MarBERT.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from typing import Optional, Dict, Any
import logging

from .config import Config
from .utils import setup_logging, count_parameters

logger = setup_logging("model.log")

class ArabicHateSpeechClassifier(nn.Module):
    """
    Arabic Hate Speech Detection model based on MarBERT.
    """
    
    def __init__(self, 
                 model_name: str = "UBC-NLP/MARBERT", 
                 num_labels: int = 2,
                 dropout_rate: float = 0.1,
                 freeze_bert: bool = False):
        """
        Initialize the model.
        
        Args:
            model_name: Name of the pre-trained model
            num_labels: Number of classification labels
            dropout_rate: Dropout rate for the classifier
            freeze_bert: Whether to freeze BERT parameters
        """
        super(ArabicHateSpeechClassifier, self).__init__()
        
        self.model_name = model_name
        self.num_labels = num_labels
        self.dropout_rate = dropout_rate
        self.freeze_bert = freeze_bert
        
        # Load pre-trained model and config
        self.config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        
        # Freeze BERT parameters if specified
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
            logger.info("BERT parameters frozen")
        
        # Get hidden size from config
        self.hidden_size = self.config.hidden_size
        
        # Classification head
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.hidden_size, num_labels)
        
        # Initialize classifier weights
        self._init_classifier_weights()
        
        # Use plain CrossEntropyLoss
        self.loss_fn = nn.CrossEntropyLoss()
        
        logger.info(f"Model initialized with {count_parameters(self)} parameters")
        logger.info(f"Trainable parameters: {sum(p.numel() for p in self.parameters() if p.requires_grad)}")
        logger.info("Loss function: CrossEntropyLoss")
    
    def _init_classifier_weights(self):
        """Initialize classifier weights."""
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, 
                input_ids: torch.Tensor, 
                attention_mask: torch.Tensor,
                labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the model.
        """
        # Get BERT outputs
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # CLS token representation
        pooled_output = bert_outputs.pooler_output
        
        # Apply dropout
        pooled_output = self.dropout(pooled_output)
        
        # Get logits
        logits = self.classifier(pooled_output)
        
        outputs = {"logits": logits}
        
        # Compute loss if labels are provided
        if labels is not None:
            loss = self.loss_fn(logits.view(-1, self.num_labels), labels.view(-1))
            outputs["loss"] = loss
        
        return outputs
    
    def get_embeddings(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Get BERT embeddings for input text."""
        with torch.no_grad():
            bert_outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            return bert_outputs.last_hidden_state
    
    def predict(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Make predictions on input data (probabilities)."""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            return torch.softmax(outputs["logits"], dim=-1)
    
    def predict_classes(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Predict class labels for input data."""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            return torch.argmax(outputs["logits"], dim=-1)

class ModelManager:
    """
    Model manager for saving, loading, and managing model checkpoints.
    """
    
    def __init__(self, config: Config):
        self.config = config
        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)
    
    def create_model(self, freeze_bert: bool = False, dropout_rate: float = 0.1) -> ArabicHateSpeechClassifier:
        """Create a new model instance."""
        model = ArabicHateSpeechClassifier(
            model_name=self.config.model_name,
            num_labels=self.config.num_labels,
            dropout_rate=dropout_rate,
            freeze_bert=freeze_bert
        )
        model.to(self.device)
        logger.info(f"Model created and moved to {self.device}")
        return model
    
    def save_model(self, model: ArabicHateSpeechClassifier, optimizer: torch.optim.Optimizer,
                   epoch: int, loss: float, accuracy: float, is_best: bool = False) -> None:
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
            "accuracy": accuracy,
            "config": self.config.__dict__
        }
        
        torch.save(checkpoint, f"{self.config.model_save_path}_epoch_{epoch}.pt")
        
        if is_best:
            torch.save(checkpoint, f"{self.config.best_model_path}.pt")
            logger.info(f"Best model saved at epoch {epoch} with accuracy {accuracy:.4f}")
        
        logger.info(f"Model checkpoint saved for epoch {epoch}")
    
    def load_model(self, model: ArabicHateSpeechClassifier, checkpoint_path: str, load_optimizer: bool = True) -> Dict[str, Any]:
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        
        loaded_info = {
            "epoch": checkpoint["epoch"],
            "loss": checkpoint["loss"],
            "accuracy": checkpoint["accuracy"]
        }
        
        if load_optimizer:
            loaded_info["optimizer_state_dict"] = checkpoint["optimizer_state_dict"]
        
        logger.info(f"Model loaded from {checkpoint_path}")
        logger.info(f"Epoch: {loaded_info['epoch']}, Loss: {loaded_info['loss']:.4f}, Accuracy: {loaded_info['accuracy']:.4f}")
        return loaded_info
    
    def load_best_model(self, model: ArabicHateSpeechClassifier) -> Dict[str, Any]:
        """Load the best model."""
        best_model_path = f"{self.config.best_model_path}.pt"
        return self.load_model(model, best_model_path)
