"""Guided lessons: a few steps per model, each tied to a moment of the run
(``phase``), and one question at the end. Turkish and English; other languages
fall back to English."""
from __future__ import annotations

L: dict[str, dict] = {}


def _lesson(model, steps, quiz):
    L[model] = {"steps": steps, "quiz": quiz}


def S(phase, tr_title, tr_text, en_title, en_text):
    return {"phase": phase, "tr": (tr_title, tr_text), "en": (en_title, en_text)}


def Q(tr_q, tr_opts, en_q, en_opts, answer):
    return {"tr": (tr_q, tr_opts), "en": (en_q, en_opts), "answer": answer}


_lesson("rnn", [
    S("rnn_start", "1 · Görev", "Ağ 'neurz' kelimesini harf harf okuyacak ve her harften sonra bir sonrakini tahmin edecek. Başlangıçta hafıza h sıfır.",
      "1 · The task", "The network reads 'neurz' letter by letter and predicts the next one after each letter. At the start the memory h is zero."),
    S("rnn_input", "2 · Harf sayıya döner", "Harf one-hot vektöre çevrilir: yalnızca kendi kutusu 1. x kutusuna tıkla ve açıklamayı oku.",
      "2 · A letter becomes numbers", "The letter becomes a one-hot vector: only its own slot is 1. Click the x box and read the explanation."),
    S("rnn_wh", "3 · Hafıza devreye girer", "Önceki h, W_hh ile çarpılıp yeni adıma taşınır. RNN'i 'tekrarlayan' yapan bu soldan sağa ok.",
      "3 · Memory joins in", "The previous h is multiplied by W_hh and carried into the new step. This left-to-right arrow is what makes it recurrent."),
    S("rnn_output", "4 · Tahmin", "Hafıza harf olasılıklarına çevrilir. En uzun çubuk tahmin, altı çizili harf doğru cevap.",
      "4 · Prediction", "The memory becomes letter probabilities. The longest bar is the guess, the underlined letter is the answer."),
    S("rnn_bwd", "5 · Hata geriye akar", "Geri yayılımda mor çubuklar her adıma dönen hata sinyalini gösterir. Başa doğru küçülüyorsa gradyan sönüyordur.",
      "5 · The error flows back", "During backpropagation the violet bars show the error signal reaching every step. If they shrink towards the start the gradient is vanishing."),
], Q("RNN'de önceki harflerin bilgisi nerede tutulur?", ["Girdi vektörü x'te", "Gizli durum h'de", "Softmax çıktısında", "Sapma b'de"],
     "Where does an RNN keep information about earlier letters?", ["In the input vector x", "In the hidden state h", "In the softmax output", "In the bias b"], 1))

_lesson("lstm", [
    S("lstm_concat", "1 · Kapılar neye bakar?", "h ve x yan yana konur; dört kapının hepsi bu 9 sayıyı okuyarak karar verir.",
      "1 · What do the gates read?", "h and x are joined; all four gates decide by reading these 9 numbers."),
    S("lstm_forget", "2 · Unutma kapısı", "f her bellek hücresi için 0–1 arası bir oran: 0 sil, 1 sakla. Kapı kutusunun altındaki renkler bu oranlar.",
      "2 · Forget gate", "f is a 0–1 ratio per memory slot: 0 erase, 1 keep. The colours under the gate box are those ratios."),
    S("lstm_input_mul", "3 · Yeni not yazmak", "Aday c̃ ne yazılacağını, giriş kapısı i ne kadar yazılacağını söyler; çarpımları deftere eklenir.",
      "3 · Writing a new note", "The candidate c̃ says what to write, the input gate i how much; their product is added to the notebook."),
    S("lstm_cell_update", "4 · Hücre durumu otoyolu", "Üstteki mavi hat üzerinde yalnızca çarpma ve toplama var. Bu sayede bilgi ve gradyan uzun mesafe taşınır.",
      "4 · The cell-state highway", "The blue line at the top only sees a multiply and an add. That is why information and gradients travel far."),
    S("lstm_hidden", "5 · Dışarıya ne söylenir?", "Çıkış kapısı o, defterin ne kadarının h olarak dışarı çıkacağını seçer.",
      "5 · What gets said out loud?", "The output gate o chooses how much of the notebook leaves as h."),
], Q("Unutma kapısı f bir hücre için 0 ise ne olur?", ["Hücredeki eski bilgi silinir", "Hücre aynen saklanır", "Yeni bilgi yazılmaz", "Çıktı sıfır olur"],
     "What happens when the forget gate f is 0 for a slot?", ["The old information in that slot is erased", "The slot is kept unchanged", "No new information is written", "The output becomes zero"], 0))

_lesson("gru", [
    S("gru_reset", "1 · Reset kapısı", "r, aday hesaplanırken geçmişin ne kadarına bakılacağını seçer.",
      "1 · Reset gate", "r chooses how much of the past is used for the candidate."),
    S("gru_update", "2 · Update kapısı", "z eski ile yeni arasında bir sürgü: 0'da eski kalır, 1'de yenisi alınır.",
      "2 · Update gate", "z is a slider between old and new: at 0 the old stays, at 1 the new one is taken."),
    S("gru_candidate", "3 · Aday durum", "Süzülmüş geçmiş r ⊙ h ve yeni harf birlikte okunup h̃ üretilir.",
      "3 · Candidate state", "The filtered past r ⊙ h and the new letter are read together to make h̃."),
    S("gru_mix", "4 · Karışım", "(1−z) kadar eski, z kadar yeni toplanır. LSTM'nin iki kapısının işini tek kapı yapar.",
      "4 · The mix", "(1−z) of the old plus z of the new. One gate does the work of two LSTM gates."),
    S("gru_bwd_done", "5 · Gradyan ne kadar uzağa ulaştı?", "Mor çubukları RNN'inkilerle karşılaştır; karışımdaki (1−z) yolu sinyali korur.",
      "5 · How far did the gradient reach?", "Compare the violet bars with the RNN's; the (1−z) path of the mix protects the signal."),
], Q("GRU'da z = 1 olan bir hücre için ne olur?", ["Eski değer aynen kalır", "Yeni aday tamamen alınır", "Hücre sıfırlanır", "Reset kapısı kapanır"],
     "In a GRU, what happens to a slot with z = 1?", ["The old value stays as it is", "The new candidate is taken completely", "The slot is zeroed", "The reset gate closes"], 1))

_lesson("attn", [
    S("attn_embed", "1 · Gömme ve konum", "Her harf öğrenilmiş bir vektöre çevrilir ve yerini anlatan P[t] eklenir.",
      "1 · Embedding and position", "Each letter becomes a learned vector and P[t], telling its place, is added."),
    S("attn_qkv", "2 · q, k, v", "Her harf bir sorgu, bir anahtar ve bir değer üretir.",
      "2 · q, k, v", "Every letter makes a query, a key and a value."),
    S("attn_scores", "3 · Kime bakayım?", "Sorgu, önceki anahtarlarla karşılaştırılır. Gelecek maskelidir.",
      "3 · Whom should I look at?", "The query is compared with the earlier keys. The future is masked."),
    S("attn_softmax", "4 · Dikkat tablosu", "Ortadaki tablonun her satırı bir harfin dikkat dağılımı; satır toplamı %100.",
      "4 · The attention table", "Each row of the table in the middle is one letter's attention; it sums to 100%."),
    S("attn_mix", "5 · Bilgiyi toplamak", "Değerler dikkat oranında toplanır; RNN'den farklı olarak geçmişin tamamına doğrudan erişilir.",
      "5 · Gathering information", "Values are summed by attention; unlike an RNN the whole past is reached directly."),
], Q("Dikkat tablosunda köşegenin üstü neden boş?", ["Hesap hatası", "Gelecekteki harfler maskelendiği için", "Değerler sıfır olduğu için", "Softmax onları siler"],
     "Why is the attention table empty above the diagonal?", ["A computing error", "Because future letters are masked", "Because the values are zero", "Softmax deletes them"], 1))

_lesson("cnn", [
    S("cnn_start", "1 · Görüntü", "8×8 piksel: beyaz 1, koyu 0. Sol panelden kendi resmini de çizebilirsin.",
      "1 · The image", "8×8 pixels: light 1, dark 0. You can also draw your own picture in the left panel."),
    S("cnn_kernels", "2 · Çekirdekler", "İki 3×3 şablon: biri dikey, biri yatay çizgi arar.",
      "2 · Kernels", "Two 3×3 templates: one looks for vertical lines, one for horizontal ones."),
    S("cnn_conv", "3 · Evrişim", "Pencere görüntüde kayar; her konumda 9 çarpım toplanıp haritaya yazılır.",
      "3 · Convolution", "The window slides over the image; at each spot 9 products are summed into the map."),
    S("cnn_pool", "4 · Havuzlama", "Her 2×2 bloktan en büyük değer seçilir; harita yarıya iner.",
      "4 · Pooling", "The largest value of each 2×2 block is kept; the map halves."),
    S("cnn_softmax", "5 · Karar", "18 sayı üç sınıfa oy verir; softmax kararı yüzdeye çevirir.",
      "5 · Decision", "18 numbers vote for three classes; softmax turns the decision into percentages."),
], Q("Aynı çekirdeğin görüntünün her yerinde kullanılmasına ne denir?", ["Havuzlama", "Ağırlık paylaşımı", "Düzleştirme", "Maskeleme"],
     "What is it called when the same kernel is used everywhere in the image?", ["Pooling", "Weight sharing", "Flattening", "Masking"], 1))


def lesson(model: str, lang: str):
    data = L.get(model)
    if not data:
        return [], None
    key = lang if lang in ("tr", "en") else "en"
    steps = [{"phase": s["phase"], "title": s[key][0], "text": s[key][1]} for s in data["steps"]]
    q, opts = data["quiz"][key]
    return steps, {"q": q, "options": opts, "answer": data["quiz"]["answer"]}
