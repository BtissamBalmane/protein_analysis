import torch
import esm
import logging

# Initialize logger (if not already initialized elsewhere in the project)
logger = logging.getLogger(__name__)


class ESM2Encoder:
    def __init__(self, model_name="esm2_t12_35M_UR50D", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        try:
            self.model, self.alphabet = esm.pretrained.load_model_and_alphabet(model_name)
            self.batch_converter = self.alphabet.get_batch_converter()
            self.model.eval().to(self.device)
            logger.info(f"Loaded model {model_name} onto {self.device}")
        except Exception as e:
            raise RuntimeError(f"Failed to load model {model_name}: {e}")

    @torch.no_grad()
    def encode(self, sequence: str):
        """
        Extract per-residue ESM-2 embeddings.
        Returns tensor of shape (L, 480)
        """
        if not sequence:
            raise ValueError("Sequence cannot be empty")

        # Convert sequence to tokens
        data = [("protein", sequence)]
        _, _, tokens = self.batch_converter(data)
        tokens = tokens.to(self.device)

        # Get embeddings from the last layer
        outputs = self.model(tokens, repr_layers=[self.model.num_layers])
        reps = outputs["representations"][self.model.num_layers]

        # Remove BOS and EOS tokens
        return reps[0, 1:-1].cpu()