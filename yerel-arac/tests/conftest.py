# pytest bu dosyayı test dosyalarından ÖNCE yükler. Burada iki şey yapıyoruz:
#
# 1) Ağ kapatma: testler hiçbir zaman internete çıkmamalı.
#    - GRADIO_ANALYTICS_ENABLED=False: Gradio içe aktarılınca/kurulunca
#      api.gradio.app'e kullanım istatistiği göndermesin.
#    - HF_HUB_OFFLINE=1: huggingface_hub (pyannote/faster-whisper'ın kullandığı)
#      Hugging Face sunucusuna hiç bağlanmasın.
#    Bu değişkenler kütüphaneler içe aktarılmadan önce ayarlanmalı; conftest.py
#    test dosyalarından önce yüklendiği için burası doğru yer.
#
# 2) Çıktı klasörü: app.py ve transkript.py sonuçları yerel-arac/ciktilar/ içine
#    de yazar. Testler gerçek klasörü kirletmesin diye her testte geçici bir
#    klasöre yönlendiriyoruz.
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ["HF_HUB_OFFLINE"] = "1"

# core.py bir üst klasörde.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core  # noqa: E402


@pytest.fixture(autouse=True)
def gecici_cikti_klasoru(monkeypatch, tmp_path):
    """Her testte core.CIKTI_KLASORU geçici bir klasörü gösterir."""
    klasor = tmp_path / "ciktilar"
    monkeypatch.setattr(core, "CIKTI_KLASORU", klasor)
    return klasor
