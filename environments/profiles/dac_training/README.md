# DAC Training

Production training profile for audio representation models over the pinned
44.1 kHz / 8 kbps DAC contract. It shares the isolated `dac_cuda129` runtime
with the `dac` tokenizer producer and adds the Hydra and AnyTrain flow closure
required by the training consumer.

The verified DAC checkpoint must be pre-populated under `$ANYTRAIN_HOME/dac`
as documented by the producer profile.

```bash
WORKSPACE_PROFILE_CONSUMER=/path/to/audio-representation-generator \
  environments/profiles/dac_training/install.sh /absolute/path/to/python
```
