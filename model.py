"""
PURE-KG: Personality + Knowledge Graph Enhanced Multimodal ABSA

Pipeline Flow:
1. Personality Mining → Clustering → P2K Kernels
2. P2K: Personality-conditioned multimodal priors (GloVe-based)
3. IAFN: KG-enhanced aspect fusion (BERT ⊕ Node2Vec)
4. Final Fusion: Personality + IAFN → Sentiment
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
import networkx as nx
import re
from node2vec import Node2Vec
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix
from transformers import BertModel, BertTokenizer, AutoTokenizer, AutoModelForSequenceClassification
import pickle
import seaborn as sns

warnings.filterwarnings('ignore')


# ==============================================================================
# SECTION 1: UTILITIES & KNOWLEDGE GRAPH
# ==============================================================================

def preprocess_text(text):
    """Lowercase, remove special characters, tokenize"""
    text = re.sub(r'[^\w\s]', '', text.lower())
    return text.split()


def build_knowledge_graph(data):
    """
    Build aspect-word-sentiment knowledge graph
    
    Args:
        data: List of dicts with keys: text, aspect, sentiment
    Returns:
        G: NetworkX graph with aspect and word nodes
    """
    G = nx.Graph()
    
    for item in data:
        text = item["text"].replace('$T$', item["aspect"])
        words = preprocess_text(text)
        aspect = item["aspect"].lower()
        polarity = item["sentiment"]
        
        # Add aspect node
        if aspect not in G:
            G.add_node(aspect, node_type='aspect')
        
        # Add word nodes and edges
        for w in words:
            if w not in G:
                G.add_node(w, node_type='word')
            
            # Edge with co-occurrence weight and sentiment polarity
            if G.has_edge(aspect, w):
                G[aspect][w]['weight'] = G[aspect][w].get('weight', 0) + 1
            else:
                G.add_edge(aspect, w, weight=1, polarity=polarity)
    
    return G


def train_node2vec(G, dimensions=300, walk_length=20, num_walks=100, 
                   workers=8, fast_mode=False):
    """
    Train Node2Vec on knowledge graph
    
    Args:
        G: NetworkX graph
        fast_mode: Use faster settings for quick experimentation
    Returns:
        model: Trained Word2Vec-style model with graph embeddings
    """
    print(f"Training Node2Vec on KG ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)...")
    
    if fast_mode:
        node2vec = Node2Vec(G, dimensions=dimensions,walk_length=walk_length,num_walks=num_walks,workers=workers,p=1,q=1,quiet=False)
        model = node2vec.fit(window=10, min_count=1, batch_words=10000,epochs=5, sg=1, workers=workers)
    else:
        node2vec = Node2Vec(
            G, dimensions=dimensions, walk_length=10, 
            num_walks=50, workers=workers, p=1, q=1, quiet=False
        )
        model = node2vec.fit(
            window=5, min_count=1, batch_words=10000, 
            epochs=1, sg=1, workers=workers)
    return model


# ==============================================================================
# SECTION 2: STEP 1 - PERSONALITY MINING
# ==============================================================================

class PersonalityExtractor(nn.Module):
    """Extract Big-Five personality traits from text/image"""
    
    def __init__(self, model_name="Minej/bert-base-personality", device='cpu'):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.device = device
        
    def extract_from_text(self, texts):
        """
        Extract Big-Five personality traits from text
        
        Args:
            texts: List of strings
        Returns:
            traits: [B, 5] tensor (O, C, E, A, N)
        """
        inputs = self.tokenizer(
            texts, return_tensors="pt", truncation=True,
            padding=True, max_length=128
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        return torch.sigmoid(outputs.logits)  # [B, 5]
    
    def extract_from_image(self, images):
        """
        Extract visual features for P2K module
        Uses ResNet-152 features as visual representation
        
        Args:
            images: [B, 3, 224, 224]
        Returns:
            visual_feat: [B, 2048]
        """
        resnet = models.resnet152(pretrained=True).to(self.device)
        resnet.eval()
        resnet = nn.Sequential(*list(resnet.children())[:-1])
        
        with torch.no_grad():
            visual_feat = resnet(images)
        
        return visual_feat.view(visual_feat.size(0), -1)


class PersonalityClustering:
    """K-Means clustering based on personality similarity"""
    
    def __init__(self, n_clusters=5):
        self.n_clusters = n_clusters
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        self.cluster_centers_ = None
        
    def fit(self, personality_features):
        """Fit clustering on Big-Five personality vectors"""
        self.kmeans.fit(personality_features)
        self.cluster_centers_ = self.kmeans.cluster_centers_
        return self
    
    def predict(self, personality_features):
        """Assign samples to personality clusters"""
        return self.kmeans.predict(personality_features)


# ==============================================================================
# SECTION 3: STEP 2 - P2K MODULE
# ==============================================================================

class P2KKernel(nn.Module):
    """
    Single P2K kernel for one personality trait
    
    Architecture:
        Text: GloVe → LSTM (context + aspect) → Inter-MHA
        Image: ResNet → Projection
        Fusion: [Text ⊕ Image] → Multimodal LSTM → h_p^k
    """
    
    def __init__(self, glove_embedding_matrix, embed_dim=300, hidden_dim=100, visual_dim=2048):
        super().__init__()
        
        # ===== TEXT BRANCH =====
        self.word_embedding = nn.Embedding.from_pretrained(
            glove_embedding_matrix, freeze=False, padding_idx=0
        )
        
        # Context and aspect LSTMs
        self.context_lstm = nn.LSTM(
            embed_dim, hidden_dim, bidirectional=True, 
            batch_first=True, dropout=0.3
        )
        self.aspect_lstm = nn.LSTM(
            embed_dim, hidden_dim, bidirectional=True,
            batch_first=True, dropout=0.3
        )
        
        # Inter-modal attention: aspect ↔ context
        self.inter_mha = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2,
            num_heads=4,
            batch_first=True,
            dropout=0.3
        )
        self.text_norm = nn.LayerNorm(hidden_dim * 2)
        
        # ===== IMAGE BRANCH =====
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        # ===== MULTIMODAL FUSION =====
        self.multimodal_lstm = nn.LSTM(
            hidden_dim * 3,  # text (200) + visual (100)
            hidden_dim * 2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3
        )
        
        self.fusion_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim * 4,
            num_heads=4,
            batch_first=True
        )
        self.fusion_norm = nn.LayerNorm(hidden_dim * 4)
        self.dropout = nn.Dropout(0.3)
        self.hidden_dim = hidden_dim
    
    def forward(self, text_indices, aspect_mask, visual_feat):
        """
        Args:
            text_indices: [B, L] token indices
            aspect_mask: [B, L] binary mask for aspect
            visual_feat: [B, 2048] visual features
        Returns:
            h_p_k: [B, 400] personality kernel features
        """
        B, L = text_indices.size()
        
        # Text processing
        word_embeds = self.dropout(self.word_embedding(text_indices))
        context_out, _ = self.context_lstm(word_embeds)
        
        # Aspect processing
        aspect_embeds = word_embeds * aspect_mask.unsqueeze(-1)
        aspect_out, _ = self.aspect_lstm(aspect_embeds)
        
        # Inter-modal attention
        aspect_rep = aspect_out.mean(dim=1, keepdim=True)
        text_attn, _ = self.inter_mha(
            aspect_rep, context_out, context_out,
            key_padding_mask=(text_indices == 0)
        )
        text_attn = self.text_norm(text_attn + aspect_rep)
        text_attn = text_attn.expand(-1, L, -1)  # [B, L, 200]
        
        # Visual processing
        visual_hidden = self.visual_proj(visual_feat)  # [B, 100]
        visual_hidden = visual_hidden.unsqueeze(1).expand(-1, L, -1)
        
        # Multimodal fusion
        mm_input = torch.cat([text_attn, visual_hidden], dim=-1)  # [B, L, 300]
        mm_out, _ = self.multimodal_lstm(mm_input)  # [B, L, 400]
        
        # Final attention pooling
        mm_query = mm_out.mean(dim=1, keepdim=True)
        final_out, _ = self.fusion_attn(mm_query, mm_out, mm_out)
        final_out = self.fusion_norm(final_out)
        
        return final_out.squeeze(1)  # [B, 400]


class P2KModule(nn.Module):
    """
    P2K with 5 kernels (one per Big-Five personality trait)
    Each kernel learns personality-conditioned multimodal priors
    """
    
    def __init__(self, glove_embedding_matrix, embed_dim=300, hidden_dim=100, 
                 num_kernels=5, visual_dim=2048):
        super().__init__()
        self.num_kernels = num_kernels
        
        # 5 kernels for Big-Five traits
        self.kernels = nn.ModuleList([
            P2KKernel(glove_embedding_matrix, embed_dim, hidden_dim, visual_dim)
            for _ in range(num_kernels)
        ])
        
        # Personality transformer for aggregation
        self.personality_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim * 4,
                nhead=4,
                dim_feedforward=hidden_dim * 16,
                batch_first=True
            ),
            num_layers=2
        )
        
    def forward(self, text_indices, aspect_mask, visual_feat, cluster_idx):
        """
        Args:
            cluster_idx: [B] personality cluster assignment
        Returns:
            h_p: [B, 400] aggregated personality features
        """
        B = text_indices.size(0)
        device = text_indices.device
        h_p = torch.zeros(B, 400, device=device)
        
        # Apply kernel based on cluster assignment
        for k in range(self.num_kernels):
            mask = (cluster_idx == k)
            if mask.any():
                h_p[mask] = self.kernels[k](
                    text_indices[mask], 
                    aspect_mask[mask], 
                    visual_feat[mask]
                )
        
        # Aggregate through transformer
        h_p = self.personality_transformer(h_p.unsqueeze(1)).squeeze(1)
        return h_p  # [B, 400]


# ==============================================================================
# SECTION 4: STEP 3 - IAFN (MODIFIED WITH KG)
# ==============================================================================

class IAFNTextual(nn.Module):
    """
    Textual representation with Knowledge Graph enhancement
    
    Architecture:
        BERT → [BERT ⊕ Node2Vec] → Linear → Intra-MHA (aspect-guided)
    """
    
    def __init__(self, bert_model='bert-base-uncased', kg_dim=300, hidden_dim=512):
        super().__init__()
        
        self.bert = BertModel.from_pretrained(bert_model)
        self.bert_dim = 768
        
        # Concatenate BERT + KG embeddings
        self.concat_proj = nn.Linear(self.bert_dim + kg_dim, hidden_dim)
        
        # Intra-modal attention (aspect-guided)
        self.intra_mha = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            batch_first=True,
            dropout=0.3
        )
        
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, input_ids, attention_mask, kg_embeds, aspect_mask):
        """
        Args:
            input_ids: [B, L] BERT input
            kg_embeds: [B, L, 300] Node2Vec embeddings
            aspect_mask: [B, L] aspect positions
        Returns:
            H_text: [B, hidden_dim] aspect-based textual features
        """
        # BERT embeddings
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        bert_embeds = bert_out.last_hidden_state  # [B, L, 768]
        
        # Concatenate BERT + KG
        combined = torch.cat([bert_embeds, kg_embeds], dim=-1)  # [B, L, 1068]
        combined = self.dropout(self.concat_proj(combined))  # [B, L, hidden_dim]
        
        # Aspect-guided query
        aspect_positions = aspect_mask.unsqueeze(-1).expand_as(combined)
        aspect_query = (combined * aspect_positions).sum(dim=1, keepdim=True)
        aspect_query = aspect_query / (aspect_mask.sum(dim=1, keepdim=True).unsqueeze(-1) + 1e-8)
        
        # Intra-modal attention
        H_text, _ = self.intra_mha(
            aspect_query, combined, combined,
            key_padding_mask=(attention_mask == 0)
        )
        H_text = self.norm(H_text + aspect_query)
        
        return H_text.squeeze(1)  # [B, hidden_dim]


class IAFNVisual(nn.Module):
    """
    Visual representation with aspect-guided attention
    
    Architecture:
        ResNet-152 → 7×7×2048 → Aspect-guided attention → h_visual
    """
    
    def __init__(self, visual_dim=2048, hidden_dim=512):
        super().__init__()
        
        # ResNet-152 (frozen)
        resnet = models.resnet152(pretrained=True)
        self.resnet = nn.Sequential(*list(resnet.children())[:-2])  # 7x7x2048
        
        for param in self.resnet.parameters():
            param.requires_grad = False
        
        # Aspect-guided gating
        self.aspect_gate = nn.Sequential(
            nn.Linear(visual_dim + hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        
    def forward(self, image, aspect_text_feat):
        """
        Args:
            image: [B, 3, 224, 224]
            aspect_text_feat: [B, hidden_dim] aspect textual representation
        Returns:
            H_visual: [B, hidden_dim] aspect-based visual features
        """
        # Extract visual features
        with torch.no_grad():
            vis_feat = self.resnet(image)  # [B, 2048, 7, 7]
        
        B, C, H, W = vis_feat.size()
        vis_feat = vis_feat.view(B, C, -1).permute(0, 2, 1)  # [B, 49, 2048]
        
        # Aspect-guided attention
        aspect_expanded = aspect_text_feat.unsqueeze(1).expand(-1, vis_feat.size(1), -1)
        gate_input = torch.cat([vis_feat, aspect_expanded], dim=-1)
        gates = self.aspect_gate(gate_input)  # [B, 49, 1]
        
        # Weighted pooling
        weighted_vis = (vis_feat * gates).sum(dim=1)  # [B, 2048]
        
        return self.visual_proj(weighted_vis)  # [B, hidden_dim]


class IAFN(nn.Module):
    """
    Image-Aspect Fusion Network (Modified with KG)
    
    Output: H_m = H_text(KG-enhanced) ⊕ H_visual
    """
    
    def __init__(self, bert_model='bert-base-uncased', kg_dim=300, 
                 hidden_dim=512, visual_dim=2048):
        super().__init__()
        
        self.textual = IAFNTextual(bert_model, kg_dim, hidden_dim)
        self.visual = IAFNVisual(visual_dim, hidden_dim)
        
        # Multimodal fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
    def forward(self, input_ids, attention_mask, kg_embeds, aspect_mask, image):
        """
        Returns:
            H_m: [B, hidden_dim] multimodal features
        """
        # KG-enhanced textual representation
        H_text = self.textual(input_ids, attention_mask, kg_embeds, aspect_mask)
        
        # Aspect-guided visual representation
        H_visual = self.visual(image, H_text)
        
        # Fusion
        H_m = torch.cat([H_text, H_visual], dim=-1)
        return self.fusion(H_m)  # [B, hidden_dim]


# ==============================================================================
# SECTION 5: STEP 4 - FINAL FUSION
# ==============================================================================

class PersonalityMultimodalFusion(nn.Module):
    """
    Final fusion layer
    
    Architecture:
        h_p (P2K) ⊕ h_m (IAFN) → Bilinear → Sentiment classifier
    """
    
    def __init__(self, p2k_dim=400, iafn_dim=512, num_classes=3):
        super().__init__()
        
        # Bilinear fusion
        self.bilinear = nn.Bilinear(p2k_dim, iafn_dim, 512)
        
        # Sentiment classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, h_p, h_m):
        """
        Args:
            h_p: [B, 400] P2K personality features
            h_m: [B, 512] IAFN multimodal features
        Returns:
            sentiment_logits: [B, 3]
        """
        fused = self.bilinear(h_p, h_m)
        return self.classifier(fused)


# ==============================================================================
# SECTION 6: COMPLETE MODEL
# ==============================================================================

class PUREKGRestructured(nn.Module):
    """
    Complete PURE-KG model
    
    Pipeline:
        1. Personality Mining → Clustering
        2. P2K: Personality-conditioned priors (GloVe)
        3. IAFN: KG-enhanced aspect fusion (BERT ⊕ Node2Vec)
        4. Final Fusion: P2K ⊕ IAFN → Sentiment
    """
    
    def __init__(self, vocab_size, glove_embedding_matrix, embed_dim=300, 
                 hidden_dim=100, p2k_kernels=5, iafn_hidden=512, 
                 num_classes=3, device='cpu'):
        super().__init__()
        
        self.device = device
        
        # Step 1: Personality mining
        self.personality_extractor = PersonalityExtractor(device=device)
        self.personality_clustering = PersonalityClustering(n_clusters=p2k_kernels)
        
        # Step 2: P2K module
        self.p2k = P2KModule(
            glove_embedding_matrix, embed_dim, hidden_dim, p2k_kernels
        )
        
        # Step 3: IAFN (KG-enhanced)
        self.iafn = IAFN('bert-base-uncased', 300, iafn_hidden)
        
        # Step 4: Final fusion
        self.fusion = PersonalityMultimodalFusion(
            hidden_dim * 4, iafn_hidden, num_classes
        )
        
    def forward(self, text_indices, bert_input_ids, bert_attention_mask,
                kg_embeds, image, aspect_mask, cluster_idx=None):
        """Complete forward pass"""
        
        # Extract visual features for P2K
        visual_feat = self.personality_extractor.extract_from_image(image)
        
        # Default cluster assignment if not provided
        if cluster_idx is None:
            cluster_idx = torch.zeros(
                text_indices.size(0), dtype=torch.long, device=text_indices.device
            )
        
        # P2K: Personality-conditioned priors
        h_p = self.p2k(text_indices, aspect_mask, visual_feat, cluster_idx)
        
        # IAFN: KG-enhanced multimodal features
        h_m = self.iafn(bert_input_ids, bert_attention_mask, kg_embeds, aspect_mask, image)
        
        # Final fusion
        sentiment_logits = self.fusion(h_p, h_m)
        
        return {
            'sentiment': sentiment_logits,
            'h_p': h_p,
            'h_m': h_m
        }


# ==============================================================================
# SECTION 7: DATASET
# ==============================================================================

class ABSADataset(Dataset):
    """Dataset for multimodal ABSA with personality and KG"""
    
    def __init__(self, data, img_dir, vocab, bert_tokenizer, node2vec_model,
                 max_len=40, transform=None):
        self.data = data
        self.img_dir = img_dir
        self.vocab = vocab
        self.bert_tokenizer = bert_tokenizer
        self.node2vec_model = node2vec_model
        self.max_len = max_len
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        text = row['text'].replace('$T$', row['aspect'])
        tokens = preprocess_text(text)
        
        # Find aspect positions
        aspect_tokens = preprocess_text(row['aspect'])
        aspect_pos = []
        for i in range(len(tokens) - len(aspect_tokens) + 1):
            if tokens[i:i+len(aspect_tokens)] == aspect_tokens:
                aspect_pos = list(range(i, i+len(aspect_tokens)))
                break
        
        # GloVe indices
        indices = [self.vocab.get(token, self.vocab['<UNK>']) for token in tokens]
        if len(indices) < self.max_len:
            indices += [self.vocab['<PAD>']] * (self.max_len - len(indices))
        else:
            indices = indices[:self.max_len]
        
        # BERT tokenization
        bert_inputs = self.bert_tokenizer(
            text, padding='max_length', truncation=True,
            max_length=self.max_len, return_tensors='pt'
        )
        
        # KG embeddings (Node2Vec)
        kg_embeds = []
        for token in tokens[:self.max_len]:
            if token in self.node2vec_model.wv:
                kg_embeds.append(torch.tensor(
                    self.node2vec_model.wv[token], dtype=torch.float32
                ))
            else:
                kg_embeds.append(torch.zeros(300, dtype=torch.float32))
        
        while len(kg_embeds) < self.max_len:
            kg_embeds.append(torch.zeros(300, dtype=torch.float32))
        kg_embeds = torch.stack(kg_embeds)
        
        # Image loading
        img_path = os.path.join(self.img_dir, row['image'])
        try:
            if os.path.exists(img_path):
                img = Image.open(img_path).convert('RGB')
            else:
                img = Image.new('RGB', (224, 224))
            img = self.transform(img) if self.transform else transforms.ToTensor()(img)
        except:
            img = Image.new('RGB', (224, 224))
            img = self.transform(img) if self.transform else transforms.ToTensor()(img)
        
        # Aspect mask
        aspect_mask = torch.zeros(self.max_len, dtype=torch.float32)
        for pos in aspect_pos:
            if pos < self.max_len:
                aspect_mask[pos] = 1.0
        
        sentiment = int(row['sentiment']) if isinstance(row['sentiment'], str) else row['sentiment']
        
        return {
            'text_indices': torch.LongTensor(indices),
            'bert_input_ids': bert_inputs['input_ids'].squeeze(0),
            'bert_attention_mask': bert_inputs['attention_mask'].squeeze(0),
            'kg_embeds': kg_embeds,
            'image': img,
            'aspect_mask': aspect_mask,
            'sentiment': torch.tensor(sentiment, dtype=torch.long)
        }


# ==============================================================================
# SECTION 8: TRAINING & EVALUATION
# ==============================================================================

def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for batch in tqdm(dataloader, desc="Training"):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        
        optimizer.zero_grad()
        
        outputs = model(
            text_indices=batch['text_indices'],
            bert_input_ids=batch['bert_input_ids'],
            bert_attention_mask=batch['bert_attention_mask'],
            kg_embeds=batch['kg_embeds'],
            image=batch['image'],
            aspect_mask=batch['aspect_mask']
        )
        
        loss = criterion(outputs['sentiment'], batch['sentiment'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs['sentiment'].max(1)
        total += batch['sentiment'].size(0)
        correct += predicted.eq(batch['sentiment']).sum().item()
    
    return total_loss / len(dataloader), 100. * correct / total


def evaluate(model, dataloader, criterion, device):
    """Evaluate model"""
    model.eval()
    total_loss, correct, total = 0, 0, 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            
            outputs = model(
                text_indices=batch['text_indices'],
                bert_input_ids=batch['bert_input_ids'],
                bert_attention_mask=batch['bert_attention_mask'],
                kg_embeds=batch['kg_embeds'],
                image=batch['image'],
                aspect_mask=batch['aspect_mask']
            )
            
            loss = criterion(outputs['sentiment'], batch['sentiment'])
            
            total_loss += loss.item()
            _, predicted = outputs['sentiment'].max(1)
            total += batch['sentiment'].size(0)
            correct += predicted.eq(batch['sentiment']).sum().item()
    
    return total_loss / len(dataloader), 100. * correct / total


def plot_training_history(history):
    """Plot training metrics"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    axes[0].plot(history['train_acc'], label='Train Acc')
    axes[0].plot(history['val_acc'], label='Val Acc')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].set_title('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Loss
    axes[1].plot(history['train_loss'], label='Train Loss')
    axes[1].plot(history['val_loss'], label='Val Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()


# ==============================================================================
# SECTION 9: MAIN PIPELINE
# ==============================================================================

def main():
    """Complete training pipeline"""
    print("=" * 80)
    print("PURE-KG: Personality + Knowledge Graph for Multimodal ABSA")
    print("=" * 80)
    
    # ==================== HYPERPARAMETERS ====================
    EMBED_DIM = 300
    HIDDEN_DIM = 100
    IAFN_HIDDEN = 512
    NUM_CLUSTERS = 5
    BATCH_SIZE = 16
    NUM_EPOCHS = 30
    LEARNING_RATE = 0.001
    MAX_LEN = 40
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # ==================== STEP 1: LOAD DATA ====================
    print("Step 1: Loading data...")
    
    train_paths = [
        r"/kaggle/input/twitter-data/twitter2015/dev.txt",
        r"/kaggle/input/twitter-data/twitter2015/test.txt",
        r"/kaggle/input/twitter-data/twitter2015/train.txt",
        r"/kaggle/input/twitter-data/twitter2017/dev.txt",
        r"/kaggle/input/twitter-data/twitter2017/train.txt",
        r"/kaggle/input/twitter-data/twitter2017/test.txt"
    ]
    train_img_dirs = [r"/kaggle/input/twitter-data/twitter2015_images"] * 3 + \
                     [r"/kaggle/input/twitter-data/twitter2017_images"] * 3
    
    train_dfs, kg_data = [], []
    
    for path, img_dir in zip(train_paths, train_img_dirs):
        texts, aspects, sentiments, images = [], [], [], []
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for i in range(0, len(lines), 4):
                text, aspect = lines[i].strip(), lines[i+1].strip()
                sentiment, image = int(lines[i+2].strip()), lines[i+3].strip()
                
                texts.append(text)
                aspects.append(aspect)
                sentiments.append(sentiment)
                images.append(image)
                
                kg_data.append({
                    "text": text.replace('$T$', aspect),
                    "aspect": aspect,
                    "sentiment": sentiment
                })
        
        train_dfs.append(pd.DataFrame({
            'text': texts, 'aspect': aspects,
            'sentiment': sentiments, 'image': images
        }))
    
    train_data = pd.concat(train_dfs, ignore_index=True)
    train_data['sentiment'] = train_data['sentiment'].map({-1: 0, 0: 1, 1: 2})
    for item in kg_data:
        item['sentiment'] = {-1: 0, 0: 1, 1: 2}[item['sentiment']]
    
    # Load test data
    test_path = r"/kaggle/input/twitter-data/twitter2015/test.txt"
    test_img_dir = r"/kaggle/input/twitter-data/twitter2015_images"
    
    texts, aspects, sentiments, images = [], [], [], []
    with open(test_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for i in range(0, len(lines), 4):
            texts.append(lines[i].strip())
            aspects.append(lines[i+1].strip())
            sentiments.append(int(lines[i+2].strip()))
            images.append(lines[i+3].strip())
    
    test_data = pd.DataFrame({
        'text': texts, 'aspect': aspects,
        'sentiment': sentiments, 'image': images
    })
    test_data['sentiment'] = test_data['sentiment'].map({-1: 0, 0: 1, 1: 2})
    
    print(f"Train: {len(train_data)} samples")
    print(f"Test: {len(test_data)} samples\n")
    
    # ==================== STEP 2: BUILD KNOWLEDGE GRAPH ====================
    print("Step 2: Building Knowledge Graph...")
    
    if os.path.exists('/kaggle/input/graphs-and-node/knowledge_graph.pkl'):
        print("Loading cached KG...")
        with open('/kaggle/input/graphs-and-node/knowledge_graph.pkl', 'rb') as f:
            G = pickle.load(f)
    else:
        G = build_knowledge_graph(kg_data)
        with open('knowledge_graph.pkl', 'wb') as f:
            pickle.dump(G, f)
        print("KG saved")
    
    print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}\n")
    
    # ==================== STEP 3: TRAIN NODE2VEC ====================
    print("Step 3: Training Node2Vec...")
    
    if os.path.exists('/kaggle/input/graphs-and-node/kg_node2vec.pkl'):
        print("Loading cached Node2Vec...")
        with open('/kaggle/input/graphs-and-node/kg_node2vec.pkl', 'rb') as f:
            node2vec_model = pickle.load(f)
    else:
        node2vec_model = train_node2vec(G, fast_mode=True)
        with open('kg_node2vec.pkl', 'wb') as f:
            pickle.dump(node2vec_model, f)
        print("Node2Vec saved")
    
    print()
    
    # ==================== STEP 4: BUILD VOCABULARY ====================
    print("Step 4: Building vocabulary...")
    
    vocab = {'<PAD>': 0, '<UNK>': 1}
    word_counts = {}
    
    for _, row in train_data.iterrows():
        text = row['text'].replace('$T$', row['aspect'])
        tokens = preprocess_text(text) + preprocess_text(row['aspect'])
        for token in tokens:
            word_counts[token] = word_counts.get(token, 0) + 1
    
    for word, count in word_counts.items():
        if count >= 2 and word not in vocab:
            vocab[word] = len(vocab)
    
    print(f"Vocabulary size: {len(vocab)}\n")
    
    # ==================== STEP 5: LOAD GLOVE ====================
    print("Step 5: Loading GloVe embeddings...")
    
    glove_matrix = np.random.normal(size=(len(vocab), EMBED_DIM))
    glove_matrix[0] = np.zeros(EMBED_DIM)
    
    glove_path = r'/kaggle/input/glove-6b-300d/glove.6B.300d.txt'
    glove_loaded = False
    
    if os.path.exists(glove_path):
        embeddings_index = {}
        with open(glove_path, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="Loading GloVe"):
                values = line.split()
                if len(values) >= EMBED_DIM + 1:
                    embeddings_index[values[0]] = np.asarray(
                        values[1:EMBED_DIM+1], dtype='float32')
        
        found = 0
        for word, idx in vocab.items():
            if word in embeddings_index:
                glove_matrix[idx] = embeddings_index[word]
                found += 1
            elif word.lower() in embeddings_index:
                glove_matrix[idx] = embeddings_index[word.lower()]
                found += 1
        
        print(f"Found {found}/{len(vocab)} words in GloVe")
        glove_loaded = True
    else:
        print("GloVe not found, using random initialization")
    
    glove_embeddings = torch.tensor(glove_matrix, dtype=torch.float32)
    print(f"GloVe shape: {glove_embeddings.shape}\n")
    
    # ==================== STEP 6: CREATE DATASETS ====================
    print("Step 6: Creating datasets...")
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    train_dataset = ABSADataset(
        train_data, train_img_dirs[0], vocab, bert_tokenizer,
        node2vec_model, MAX_LEN, transform
    )
    
    test_dataset = ABSADataset(
        test_data, test_img_dir, vocab, bert_tokenizer,
        node2vec_model, MAX_LEN, transform
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=(device.type == 'cuda')
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=(device.type == 'cuda')
    )
    
    print(f"Train dataset: {len(train_dataset)}")
    print(f"Test dataset: {len(test_dataset)}\n")
    
    # ==================== STEP 7: INITIALIZE MODEL ====================
    print("Step 7: Initializing model...")
    
    model = PUREKGRestructured(
        vocab_size=len(vocab),
        glove_embedding_matrix=glove_embeddings,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        p2k_kernels=NUM_CLUSTERS,
        iafn_hidden=IAFN_HIDDEN,
        num_classes=3,
        device=device
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}\n")
    
    # ==================== STEP 8: PERSONALITY CLUSTERING ====================
    print("Step 8: Training personality clustering...")
    
    personality_features = []
    model.eval()
    
    with torch.no_grad():
        for batch in tqdm(train_loader, desc="Extracting personality"):
            # Simplified: using dummy texts
            texts = ["sample text"] * len(batch['text_indices'])
            traits = model.personality_extractor.extract_from_text(texts)
            personality_features.append(traits.cpu().numpy())
    
    personality_features = np.vstack(personality_features)
    model.personality_clustering.fit(personality_features)
    
    cluster_labels = model.personality_clustering.predict(personality_features)
    print(f"Cluster distribution: {np.bincount(cluster_labels)}\n")
    
    # ==================== STEP 9: TRAINING ====================
    print("=" * 80)
    print("Step 9: Training")
    print("=" * 80)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    
    best_val_acc = 0
    patience_counter = 0
    patience = 7
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Evaluate
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)
        
        # Update scheduler
        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print results
        print(f"Train: Loss={train_loss:.4f}, Acc={train_acc:.2f}%")
        print(f"Val:   Loss={val_loss:.4f}, Acc={val_acc:.2f}%")
        print(f"LR: {current_lr:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'history': history,
                'vocab': vocab,
                'glove_loaded': glove_loaded}
            
            torch.save(checkpoint, 'best_pure_kg.pth')
            print(f"✓ Best model saved (Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            print(f"No improvement ({patience_counter}/{patience})")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    # ==================== STEP 10: FINAL RESULTS ====================
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"GloVe Loaded: {glove_loaded}")
    print(f"KG Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    
    # Plot history
    plot_training_history(history)
    
    # Save history
    pd.DataFrame(history).to_csv('training_history.csv', index=False)
    print("\nHistory saved to 'training_history.csv'")
    
    return model, history, best_val_acc


if __name__ == '__main__':
    model, history, best_acc = main()
    print("\n✅ Pipeline complete!")
