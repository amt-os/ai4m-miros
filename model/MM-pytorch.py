

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from transformers import Wav2Vec2Model, Wav2Vec2Config, AdamW, BertConfig, BertModel

# ### Music Notation Encoder (Using MusicBERT) ###
# class MusicNotationEncoder(nn.Module):
#     def __init__(self, output_dim=128):
#         super(MusicNotationEncoder, self).__init__()
#         config = BertConfig(
#             hidden_size=128,
#             num_attention_heads=8,
#             num_hidden_layers=6,
#             max_position_embeddings=1024  # Increase max position embeddings to 1024
#         )
#         self.transformer = BertModel(config)
#         self.output_projection = nn.Linear(config.hidden_size, output_dim)

#     def forward(self, input_ids, attention_mask):
#         outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
#         hidden_state = outputs.last_hidden_state
#         projected_state = self.output_projection(hidden_state)
#         return projected_state

# ### Music Audio Encoder (Using Wav2Vec2) ###
# class MusicAudioEncoder(nn.Module):
#     def __init__(self, model_name='facebook/wav2vec2-base', output_dim=128, target_seq_length=1024):
#         super(MusicAudioEncoder, self).__init__()
#         config = Wav2Vec2Config.from_pretrained(model_name)
#         config.feat_extract_norm = "group"
#         self.wav2vec = Wav2Vec2Model(config)
#         self.output_projection = nn.Linear(config.hidden_size, output_dim)
#         self.target_seq_length = target_seq_length

#     def forward(self, x):
#         # Reshape input to meet Wav2Vec2's expected input format
#         batch_size, channels, seq_length = x.shape
#         x = x.view(batch_size, -1)  # Flatten input to (batch_size, channels * seq_length)

#         # Pass reshaped input through Wav2Vec2 model
#         outputs = self.wav2vec(input_values=x)
#         hidden_state = outputs.last_hidden_state  # (batch_size, wav2vec_seq_length, hidden_size)

#         # Forcefully resize hidden_state to match the target sequence length
#         hidden_state = F.interpolate(hidden_state.transpose(1, 2), size=self.target_seq_length).transpose(1, 2)
#         projected_state = self.output_projection(hidden_state)  # (batch_size, target_seq_length, output_dim)
#         return projected_state

# ### Shared Encoder ###
# class SharedEncoder(nn.Module):
#     def __init__(self, d_model=128):
#         super(SharedEncoder, self).__init__()
#         self.shared_transformer = nn.TransformerEncoderLayer(d_model=d_model, nhead=8)

#     def forward(self, embeddings):
#         encoded = self.shared_transformer(embeddings)
#         return encoded

# ### Contrastive Loss ###
# class ContrastiveLoss(nn.Module):
#     def __init__(self, margin=1.0):
#         super(ContrastiveLoss, self).__init__()
#         self.margin = margin

#     def forward(self, y_true, y_pred):
#         pos_distances = torch.norm(y_true - y_pred, dim=-1)
#         neg_distances = torch.norm(y_true[:, None, :] - y_pred[None, :, :], dim=-1)
#         pos_loss = torch.mean(pos_distances)
#         neg_loss = torch.mean(nn.functional.relu(self.margin - neg_distances))
#         loss = pos_loss + neg_loss
#         return loss

# ### Training Setup ###
# batch_size = 2
# seq_length = 1024
# input_vocab_size = 128
# input_dim = 128
# epochs = 2

# # Data
# x = torch.randn(batch_size, 1, 32767)
# labels = torch.randint(0, 596, (batch_size, seq_length), requires_grad=False)
# print(len(x),len(labels))



# # Model initialization
# notation_encoder = MusicNotationEncoder(output_dim=128)
# audio_encoder = MusicAudioEncoder(output_dim=128, target_seq_length=seq_length)
# shared_encoder = SharedEncoder(d_model=128)
# contrastive_loss = ContrastiveLoss()

# # Optimizers
# optimizer_notation = AdamW(notation_encoder.parameters(), lr=1e-4)
# optimizer_audio = AdamW(audio_encoder.parameters(), lr=1e-4)
# optimizer_shared = AdamW(shared_encoder.parameters(), lr=1e-4)

# # Training loop for Music Notation and Audio Encoders
# for epoch in range(epochs):
#     # Zero gradients
#     optimizer_notation.zero_grad()
#     optimizer_audio.zero_grad()

#     # Forward passes
#     notation_embeddings = notation_encoder(input_ids=labels, attention_mask=(labels != 0).long())
#     audio_embeddings = audio_encoder(x)  # Forcefully resized to match notation_embeddings' length

#     # Compute contrastive loss and backpropagate
#     loss = contrastive_loss(notation_embeddings, audio_embeddings)
#     loss.backward()

#     # Optimizer steps
#     optimizer_notation.step()
#     optimizer_audio.step()

#     print(f'Epoch {epoch + 1}, Encoder Loss: {loss.item()}')

# # Freeze audio and notation encoders
# for param in notation_encoder.parameters():
#     param.requires_grad = False
# for param in audio_encoder.parameters():
#     param.requires_grad = False

# # Shared Encoder training
# for epoch in range(epochs):
#     optimizer_shared.zero_grad()

#     with torch.no_grad():
#         notation_embeddings = notation_encoder(input_ids=labels, attention_mask=(labels != 0).long())
#         audio_embeddings = audio_encoder(x)

#     # Forward pass through Shared Encoder and compute contrastive loss
#     projected_notation_embeddings = shared_encoder(notation_embeddings)
#     projected_audio_embeddings = shared_encoder(audio_embeddings)
#     loss = contrastive_loss(projected_notation_embeddings, projected_audio_embeddings)

#     # Backpropagation
#     loss.backward()
#     optimizer_shared.step()

#     print(f'Epoch {epoch + 1}, Shared Encoder Loss: {loss.item()}')

# # Optional: Model inference
# with torch.no_grad():
#     print("Training completed.")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2Model, Wav2Vec2Config, AdamW, BertConfig, BertModel

### Music Notation Encoder (Using MusicBERT) ###
class MusicNotationEncoder(nn.Module):
    def __init__(self, output_dim=128):
        super(MusicNotationEncoder, self).__init__()
        config = BertConfig(
            hidden_size=128,
            num_attention_heads=8,
            num_hidden_layers=6,
            max_position_embeddings=1024
        )
        self.transformer = BertModel(config)
        self.output_projection = nn.Linear(config.hidden_size, output_dim)

    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        hidden_state = outputs.last_hidden_state
        projected_state = self.output_projection(hidden_state)
        return projected_state

### Music Audio Encoder (Using Wav2Vec2) ###
class MusicAudioEncoder(nn.Module):
    def __init__(self, model_name='facebook/wav2vec2-base', output_dim=128, target_seq_length=1024):
        super(MusicAudioEncoder, self).__init__()
        config = Wav2Vec2Config.from_pretrained(model_name)
        config.feat_extract_norm = "group"
        self.wav2vec = Wav2Vec2Model(config)
        self.output_projection = nn.Linear(config.hidden_size, output_dim)
        self.target_seq_length = target_seq_length

    def forward(self, x):
        batch_size, channels, seq_length = x.shape
        x = x.view(batch_size, -1)  # Flatten input to (batch_size, total_features)

        # Wav2Vec2 forward pass
        outputs = self.wav2vec(input_values=x)
        hidden_state = outputs.last_hidden_state

        # Resize hidden_state to match target sequence length
        hidden_state = F.interpolate(hidden_state.transpose(1, 2), size=self.target_seq_length).transpose(1, 2)
        projected_state = self.output_projection(hidden_state)
        return projected_state

### Shared Encoder ###
class SharedEncoder(nn.Module):
    def __init__(self, d_model=128):
        super(SharedEncoder, self).__init__()
        self.shared_transformer = nn.TransformerEncoderLayer(d_model=d_model, nhead=8)

    def forward(self, embeddings):
        return self.shared_transformer(embeddings)

### Contrastive Loss ###
class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, y_true, y_pred):
        pos_distances = torch.norm(y_true - y_pred, dim=-1)
        neg_distances = torch.norm(y_true[:, None, :] - y_pred[None, :, :], dim=-1)
        pos_loss = torch.mean(pos_distances)
        neg_loss = torch.mean(nn.functional.relu(self.margin - neg_distances))
        return pos_loss + neg_loss

### Training Setup ###
batch_size = 2
seq_length = 1024
input_vocab_size = 128
input_dim = 128
epochs = 2

# Data (Updated to keep labels within the bounds of the vocabulary size)
x = torch.randn(batch_size, 1, 32767)
labels = torch.randint(0, input_vocab_size, (batch_size, seq_length), requires_grad=False)
attention_mask = (labels != 0).long()

# Model initialization
notation_encoder = MusicNotationEncoder(output_dim=128)
audio_encoder = MusicAudioEncoder(output_dim=128, target_seq_length=seq_length)
shared_encoder = SharedEncoder(d_model=128)
contrastive_loss = ContrastiveLoss()

# Optimizers
optimizer_notation = AdamW(notation_encoder.parameters(), lr=1e-4)
optimizer_audio = AdamW(audio_encoder.parameters(), lr=1e-4)
optimizer_shared = AdamW(shared_encoder.parameters(), lr=1e-4)

# Define loss functions
criterion_notation = nn.CrossEntropyLoss(ignore_index=0)
criterion_audio = nn.MSELoss()

### Stage 1: Train Music Notation Encoder ###
print("Training Music Notation Encoder...")
notation_encoder.train()
for epoch in range(epochs):
    optimizer_notation.zero_grad()
    notation_embeddings = notation_encoder(input_ids=labels, attention_mask=attention_mask)
    outputs = notation_embeddings.view(-1, notation_embeddings.size(-1))
    labels_flat = labels.view(-1)

    loss = criterion_notation(outputs, labels_flat)
    loss.backward()
    optimizer_notation.step()
    print(f"Epoch {epoch + 1}, Notation Encoder Loss: {loss.item()}")

### Stage 2: Train Music Audio Encoder ###
print("\nTraining Music Audio Encoder...")
audio_encoder.train()
for epoch in range(epochs):
    optimizer_audio.zero_grad()
    audio_embeddings = audio_encoder(x)

    # Reshape x to (batch_size, seq_length, feature_dim) format, then interpolate
    resized_x = F.interpolate(x.view(batch_size, 1, -1), size=(audio_embeddings.size(1) * audio_embeddings.size(2),))
    resized_x = resized_x.view(batch_size, audio_embeddings.size(1), audio_embeddings.size(2))

    loss = criterion_audio(audio_embeddings, resized_x)
    loss.backward()
    optimizer_audio.step()
    print(f"Epoch {epoch + 1}, Audio Encoder Loss: {loss.item()}")



# Freeze encoders
for param in notation_encoder.parameters():
    param.requires_grad = False
for param in audio_encoder.parameters():
    param.requires_grad = False

### Stage 3: Train Shared Encoder ###
print("\nTraining Shared Encoder with Contrastive Loss...")
notation_encoder.eval()
audio_encoder.eval()
for epoch in range(epochs):
    optimizer_shared.zero_grad()

    with torch.no_grad():
        new_notation_embeddings = notation_encoder(input_ids=labels, attention_mask=attention_mask)
        new_audio_embeddings = audio_encoder(x)

    projected_notation_embeddings = shared_encoder(new_notation_embeddings)
    projected_audio_embeddings = shared_encoder(new_audio_embeddings)

    loss = contrastive_loss(projected_notation_embeddings, projected_audio_embeddings)
    loss.backward()
    optimizer_shared.step()
    print(f"Epoch {epoch + 1}, Shared Encoder Loss: {loss.item()}")

print("\nTraining completed.")
