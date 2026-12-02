"""Every concept neurz shows, explained at three levels in Turkish and English.

simple  everyday-language picture, no formulas
detail  what really happens and why it matters
math    the formula and what each symbol means

Texts may use a little HTML (<b>, <i>, <br>) because the GUI renders them.
"""
from __future__ import annotations

LEVELS = ("simple", "detail", "math")

G: dict[str, dict[str, dict[str, str]]] = {}


def _c(key, tr_title, tr_simple, tr_detail, tr_math, en_title, en_simple, en_detail, en_math, related=()):
    G[key] = {
        "tr": {"title": tr_title, "simple": tr_simple, "detail": tr_detail, "math": tr_math},
        "en": {"title": en_title, "simple": en_simple, "detail": en_detail, "math": en_math},
        "related": list(related),
    }


# ------------------------------------------------------------------ families
_c("rnn",
   "RNN · Tekrarlayan Sinir Ağı",
   "Bir cümleyi kelime kelime okuyan biri gibidir: her yeni kelimeyi okurken o ana kadar okuduklarının kısa bir özetini aklında tutar. Bu özete <b>gizli durum</b> denir.",
   "RNN aynı küçük hücreyi her zaman adımında tekrar tekrar kullanır. Hücre iki şey alır: o anki girdi x<sub>t</sub> ve bir önceki adımın gizli durumu h<sub>t−1</sub>. İkisini ağırlıklarla çarpıp toplar, tanh'tan geçirir ve yeni gizli durumu h<sub>t</sub> üretir. Ağırlıklar bütün adımlarda <b>aynıdır</b>; ağın \"hafızası\" yalnızca h vektörüdür. Zayıf yanı: uzun dizilerde eski bilgi hızla silinir (bkz. kaybolan gradyan).",
   "h<sub>t</sub> = tanh(W<sub>xh</sub>·x<sub>t</sub> + W<sub>hh</sub>·h<sub>t−1</sub> + b<sub>h</sub>)<br>y<sub>t</sub> = softmax(W<sub>hy</sub>·h<sub>t</sub> + b<sub>y</sub>)",
   "RNN · Recurrent Neural Network",
   "It reads like a person going through a sentence word by word, keeping a short summary of everything read so far. That summary is the <b>hidden state</b>.",
   "An RNN reuses one small cell at every time step. The cell takes the current input x<sub>t</sub> and the previous hidden state h<sub>t−1</sub>, multiplies each by a weight matrix, adds them, squashes the sum with tanh and outputs the new hidden state h<sub>t</sub>. The weights are the <b>same</b> at every step; the network's only memory is the vector h. Its weak spot: in long sequences old information fades quickly (see vanishing gradient).",
   "h<sub>t</sub> = tanh(W<sub>xh</sub>·x<sub>t</sub> + W<sub>hh</sub>·h<sub>t−1</sub> + b<sub>h</sub>)<br>y<sub>t</sub> = softmax(W<sub>hy</sub>·h<sub>t</sub> + b<sub>y</sub>)",
   ("hidden_state", "unrolling", "vanishing_gradient"))

_c("lstm",
   "LSTM · Uzun Kısa-Süreli Bellek",
   "RNN'e bir <b>not defteri</b> eklenmiş hâlidir. Üç kapı vardır: biri neyi sileceğine, biri neyi yazacağına, biri de defterden ne kadarını dışarı söyleyeceğine karar verir. Böylece önemli bilgi uzun süre kaybolmaz.",
   "LSTM'nin iki ayrı belleği vardır: uzun süreli <b>hücre durumu</b> c<sub>t</sub> ve kısa süreli <b>gizli durum</b> h<sub>t</sub>. Hücre durumu, üstte düz bir \"otoyol\" gibi akar; üzerinde yalnızca çarpma (unutma) ve toplama (yeni bilgi ekleme) olur. Toplama işlemi sayesinde gradyan geriye doğru zayıflamadan akabilir; LSTM'yi uzun dizilerde RNN'den başarılı kılan budur. Kapılar sigmoid kullanır, çünkü 0 ile 1 arası bir değer \"ne kadar geçsin\" demektir.",
   "f = σ(W<sub>f</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>f</sub>)<br>i = σ(W<sub>i</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>i</sub>)<br>c̃ = tanh(W<sub>c</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>c</sub>)<br>c<sub>t</sub> = f ⊙ c<sub>t−1</sub> + i ⊙ c̃<br>o = σ(W<sub>o</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>o</sub>)<br>h<sub>t</sub> = o ⊙ tanh(c<sub>t</sub>)",
   "LSTM · Long Short-Term Memory",
   "An RNN with a <b>notebook</b>. Three gates decide what to erase, what to write and how much of the notebook to say out loud, so important information survives for a long time.",
   "An LSTM keeps two memories: the long-term <b>cell state</b> c<sub>t</sub> and the short-term <b>hidden state</b> h<sub>t</sub>. The cell state runs along the top like a highway; only a multiplication (forgetting) and an addition (writing) touch it. Because of that addition, gradients can flow backwards without shrinking, which is why LSTMs handle long sequences far better than plain RNNs. Gates use sigmoid because a value between 0 and 1 means \"how much may pass\".",
   "f = σ(W<sub>f</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>f</sub>)<br>i = σ(W<sub>i</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>i</sub>)<br>c̃ = tanh(W<sub>c</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>c</sub>)<br>c<sub>t</sub> = f ⊙ c<sub>t−1</sub> + i ⊙ c̃<br>o = σ(W<sub>o</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>o</sub>)<br>h<sub>t</sub> = o ⊙ tanh(c<sub>t</sub>)",
   ("cell_state", "forget_gate", "input_gate", "output_gate"))

_c("gru",
   "GRU · Kapılı Tekrarlayan Birim",
   "LSTM'nin sadeleştirilmiş kardeşidir. Ayrı bir not defteri yoktur; tek bir hafıza vardır ve iki kapı karar verir: eskiden ne kadarına bakayım (reset), eskiyi ne kadar yenisiyle değiştireyim (update).",
   "GRU, LSTM'nin hücre ve gizli durumunu tek bir h<sub>t</sub> vektöründe birleştirir. <b>Reset kapısı</b> r, yeni aday hesaplanırken geçmişin ne kadarının kullanılacağını belirler. <b>Update kapısı</b> z ise eski durum ile yeni aday arasında bir karışım oranıdır: z = 0 ise hiçbir şey değişmez, z = 1 ise tamamen yeni aday alınır. Daha az parametre ile çoğu görevde LSTM'ye yakın sonuç verir.",
   "r = σ(W<sub>r</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>r</sub>)<br>z = σ(W<sub>z</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>z</sub>)<br>h̃ = tanh(W<sub>h</sub>[r ⊙ h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>h</sub>)<br>h<sub>t</sub> = (1 − z) ⊙ h<sub>t−1</sub> + z ⊙ h̃",
   "GRU · Gated Recurrent Unit",
   "LSTM's leaner sibling. There is no separate notebook, just one memory, and two gates decide: how much of the past should I look at (reset), and how much should I replace the old with the new (update).",
   "A GRU merges the LSTM's cell and hidden state into a single vector h<sub>t</sub>. The <b>reset gate</b> r decides how much of the past is used when the new candidate is computed. The <b>update gate</b> z is a mixing ratio between the old state and the candidate: z = 0 keeps everything, z = 1 takes the candidate completely. With fewer parameters it gets close to an LSTM on most tasks.",
   "r = σ(W<sub>r</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>r</sub>)<br>z = σ(W<sub>z</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>z</sub>)<br>h̃ = tanh(W<sub>h</sub>[r ⊙ h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>h</sub>)<br>h<sub>t</sub> = (1 − z) ⊙ h<sub>t−1</sub> + z ⊙ h̃",
   ("reset_gate", "update_gate", "gru_mix"))

_c("cnn",
   "CNN · Evrişimli Sinir Ağı",
   "Bir resme büyüteçle bakan biri gibidir: küçük bir pencereyi resmin üzerinde gezdirir ve her yerde \"burada dikey çizgi var mı?\", \"yatay çizgi var mı?\" diye sorar. Cevaplar yeni bir resim (özellik haritası) oluşturur.",
   "CNN, görüntüdeki desenleri yerinden bağımsız olarak bulur. <b>Çekirdek</b> (kernel) denen küçük ağırlık matrisi resmin her konumunda aynı şekilde uygulanır; bu yüzden bir çizgi sol üstte de sağ altta da aynı biçimde tanınır. Ardından ReLU negatifleri atar, max-pooling haritayı küçültür, düzleştirme (flatten) her şeyi tek vektöre çevirir ve yoğun katman sınıf puanlarını üretir.",
   "F<sub>k</sub>[r, c] = Σ<sub>i,j</sub> x[r+i, c+j] · K<sub>k</sub>[i, j]<br>R = max(0, F)<br>P[r, c] = max R[2r:2r+2, 2c:2c+2]<br>p = softmax(W · flatten(P) + b)",
   "CNN · Convolutional Neural Network",
   "It looks at an image the way you would with a magnifying glass: a small window slides across the picture and at every spot asks \"is there a vertical line here?\", \"a horizontal one?\". The answers form a new picture, the feature map.",
   "A CNN finds patterns wherever they are. A small weight matrix, the <b>kernel</b>, is applied the same way at every position, so a line is recognised top-left and bottom-right alike. ReLU then drops negatives, max-pooling shrinks the map, flatten turns it into one vector, and a dense layer produces class scores.",
   "F<sub>k</sub>[r, c] = Σ<sub>i,j</sub> x[r+i, c+j] · K<sub>k</sub>[i, j]<br>R = max(0, F)<br>P[r, c] = max R[2r:2r+2, 2c:2c+2]<br>p = softmax(W · flatten(P) + b)",
   ("kernel", "convolution", "relu", "maxpool"))

# ------------------------------------------------------------------ shared building blocks
_c("one_hot",
   "One-hot kodlama",
   "Ağ harfleri tanımaz, yalnızca sayıları tanır. Bu yüzden her harfe bir \"lamba\" ayrılır: 'n' için yalnızca 1. lamba yanar, 'e' için yalnızca 2. lamba yanar.",
   "Sözlükte 5 harf var (n, e, u, r, z). Her harf 5 uzunluklu bir vektöre çevrilir; harfin sırasındaki eleman 1, diğerleri 0'dır. Böylece harfler arasında sahte bir büyüklük sırası oluşmaz ('z', 'n'den \"büyük\" değildir).",
   "x = e<sub>k</sub> ∈ {0,1}<sup>5</sup>, Σ x = 1<br>'u' → [0, 0, 1, 0, 0]",
   "One-hot encoding",
   "The network doesn't know letters, only numbers. So every letter gets its own \"lamp\": for 'n' only lamp 1 lights up, for 'e' only lamp 2.",
   "The vocabulary has 5 letters (n, e, u, r, z). Each letter becomes a length-5 vector with a 1 at the letter's position and 0 elsewhere. This avoids inventing a fake ordering between letters ('z' isn't \"bigger\" than 'n').",
   "x = e<sub>k</sub> ∈ {0,1}<sup>5</sup>, Σ x = 1<br>'u' → [0, 0, 1, 0, 0]")

_c("hidden_state",
   "Gizli durum (h)",
   "Ağın o ana kadar okuduklarından aklında tuttuğu kısa özet. Her yeni harfle güncellenir.",
   "h<sub>t</sub>, 4 sayıdan oluşan bir vektördür (bu örnekte). İçindeki sayılar insan için doğrudan anlamlı değildir; ağ eğitim sırasında bu 4 sayıya \"şu ana kadar hangi harfleri gördüm\" bilgisini sıkıştırmayı öğrenir. Başlangıçta h<sub>−1</sub> sıfırdır, yani ağ hiçbir şey hatırlamaz.",
   "h<sub>t</sub> ∈ (−1, 1)<sup>4</sup><br>h<sub>−1</sub> = 0",
   "Hidden state (h)",
   "The network's short summary of everything it has read so far. It is updated with every new letter.",
   "h<sub>t</sub> is a vector of 4 numbers here. The numbers aren't meaningful to a human directly; during training the network learns to squeeze \"which letters have I seen so far\" into them. At the start h<sub>−1</sub> is zero: the network remembers nothing.",
   "h<sub>t</sub> ∈ (−1, 1)<sup>4</sup><br>h<sub>−1</sub> = 0")

_c("timestep",
   "Zaman adımı (t)",
   "Dizideki sıra numarası. 'neurz' kelimesinde 'n' t=0, 'e' t=1'dir.",
   "Tekrarlayan ağlar diziyi tek tek işler. Her adımda bir girdi okunur, gizli durum güncellenir ve isteğe bağlı bir çıktı üretilir. Adım sayısı dizinin uzunluğuna eşittir; ağırlıklar ise adımdan adıma değişmez.",
   "t = 0, 1, …, T−1<br>T = 4 (n→e, e→u, u→r, r→z)",
   "Time step (t)",
   "The position in the sequence. In 'neurz', 'n' is t=0 and 'e' is t=1.",
   "Recurrent networks process a sequence one item at a time. At every step one input is read, the hidden state is updated and an output may be produced. The number of steps equals the sequence length; the weights stay the same from step to step.",
   "t = 0, 1, …, T−1<br>T = 4 (n→e, e→u, u→r, r→z)")

_c("unrolling",
   "Zamanda açma (unrolling)",
   "Aslında tek bir hücre var; ama her adımı yan yana çizersek ağın zaman içinde nasıl çalıştığını görebiliriz. Ekrandaki sütunlar aynı hücrenin farklı anlardaki hâlidir.",
   "Tekrarlayan bir ağı eğitmek için onu zamanda açarız: T adım, T kopya hücre gibi çizilir ve hepsi aynı ağırlıkları paylaşır. Geri yayılım bu açılmış ağ üzerinde yapılır (BPTT: zaman içinde geri yayılım).",
   "h<sub>0</sub> → h<sub>1</sub> → … → h<sub>T−1</sub>, ∀t: W<sub>xh</sub>, W<sub>hh</sub> aynı",
   "Unrolling in time",
   "There is really only one cell, but drawing every step side by side shows how the network works over time. The columns on screen are the same cell at different moments.",
   "To train a recurrent network we unroll it: T steps are drawn as T copies of the cell, all sharing the same weights. Backpropagation runs over this unrolled graph (BPTT, backpropagation through time).",
   "h<sub>0</sub> → h<sub>1</sub> → … → h<sub>T−1</sub>, same W<sub>xh</sub>, W<sub>hh</sub> for all t")

_c("weights_xh",
   "Girdi ağırlıkları (W<sub>xh</sub>)",
   "Yeni gelen harfin hafızaya ne kadar ve nasıl etki edeceğini belirleyen ayar düğmeleri.",
   "W<sub>xh</sub> 4×5 bir matristir. One-hot bir girdiyle çarpıldığında aslında matrisin o harfe ait <b>sütununu</b> seçer. Yani her harf, eğitimle öğrenilmiş kendi 4 sayılık \"izini\" gizli duruma ekler.",
   "W<sub>xh</sub> ∈ ℝ<sup>4×5</sup><br>W<sub>xh</sub>·e<sub>k</sub> = W<sub>xh</sub>[:, k]",
   "Input weights (W<sub>xh</sub>)",
   "The tuning knobs that decide how a new letter affects the memory.",
   "W<sub>xh</sub> is a 4×5 matrix. Multiplied by a one-hot input it simply selects that letter's <b>column</b>, so each letter adds its own learned 4-number \"imprint\" to the hidden state.",
   "W<sub>xh</sub> ∈ ℝ<sup>4×5</sup><br>W<sub>xh</sub>·e<sub>k</sub> = W<sub>xh</sub>[:, k]")

_c("weights_hh",
   "Tekrar ağırlıkları (W<sub>hh</sub>)",
   "Eski hafızanın yeni hafızaya nasıl aktarılacağını belirleyen düğmeler. RNN'i \"tekrarlayan\" yapan bu bağlantıdır.",
   "W<sub>hh</sub> 4×4 bir matristir ve h<sub>t−1</sub>'i h<sub>t</sub>'ye taşır. Her adımda yeniden çarpıldığı için büyük değerler patlamaya, küçük değerler sönmeye yol açar; kaybolan/patlayan gradyan sorununun kaynağı budur.",
   "W<sub>hh</sub> ∈ ℝ<sup>4×4</sup><br>∂h<sub>t</sub>/∂h<sub>t−k</sub> ≈ Π (diag(1−h²) · W<sub>hh</sub>)",
   "Recurrent weights (W<sub>hh</sub>)",
   "The knobs that decide how the old memory is carried into the new one. This connection is what makes an RNN recurrent.",
   "W<sub>hh</sub> is 4×4 and carries h<sub>t−1</sub> into h<sub>t</sub>. Because it is multiplied again at every step, large values blow up and small values die out: the root of the vanishing/exploding gradient problem.",
   "W<sub>hh</sub> ∈ ℝ<sup>4×4</sup><br>∂h<sub>t</sub>/∂h<sub>t−k</sub> ≈ Π (diag(1−h²) · W<sub>hh</sub>)",
   ("vanishing_gradient",))

_c("weights_hy",
   "Çıkış ağırlıkları (W<sub>hy</sub>)",
   "Hafızadaki 4 sayıyı, 5 harfin her biri için bir puana çeviren düğmeler.",
   "W<sub>hy</sub> 5×4 bir matristir. h<sub>t</sub> ile çarpılınca her harf için bir ham puan (logit) çıkar; softmax bu puanları olasılığa çevirir.",
   "z<sub>t</sub> = W<sub>hy</sub>·h<sub>t</sub> + b<sub>y</sub> ∈ ℝ<sup>5</sup>",
   "Output weights (W<sub>hy</sub>)",
   "The knobs that turn the 4 memory numbers into a score for each of the 5 letters.",
   "W<sub>hy</sub> is 5×4. Multiplied by h<sub>t</sub> it gives one raw score (logit) per letter; softmax turns these into probabilities.",
   "z<sub>t</sub> = W<sub>hy</sub>·h<sub>t</sub> + b<sub>y</sub> ∈ ℝ<sup>5</sup>",
   ("softmax",))

_c("bias",
   "Sapma (b) ve toplama",
   "Her nöronun kendi \"varsayılan eğilimi\". Girdi hiç yokken bile nöronu biraz açık ya da kapalı tutar.",
   "İki katkı (girdi ve eski hafıza) toplandıktan sonra sapma vektörü b eklenir. Bu toplam a<sub>t</sub>, henüz sıkıştırılmamış ham değerdir (ön-aktivasyon). Sapma, aktivasyon eğrisini sağa sola kaydırarak nöronun ne zaman \"ateşleyeceğini\" ayarlar.",
   "a<sub>t</sub> = W<sub>xh</sub>·x<sub>t</sub> + W<sub>hh</sub>·h<sub>t−1</sub> + b<sub>h</sub>",
   "Bias (b) and the sum",
   "Each neuron's own \"default tendency\". It keeps the neuron a little on or off even with no input.",
   "After the two contributions (input and old memory) are added, the bias vector b is added. The total a<sub>t</sub> is the raw, not yet squashed value (pre-activation). The bias shifts the activation curve, setting when the neuron \"fires\".",
   "a<sub>t</sub> = W<sub>xh</sub>·x<sub>t</sub> + W<sub>hh</sub>·h<sub>t−1</sub> + b<sub>h</sub>")

_c("tanh",
   "tanh aktivasyonu",
   "Çok büyük ya da çok küçük sayıları −1 ile +1 arasına sıkıştıran yumuşak bir sınırlayıcı. Böylece hafıza taşmaz.",
   "tanh S biçimli bir eğridir: 0 civarında neredeyse düz bir çizgi gibi davranır, uçlarda −1 ve +1'e yapışır. Çıktısı sıfır merkezlidir; bu da öğrenmeyi kolaylaştırır. Uçlara yapıştığı bölgede türevi sıfıra yaklaşır; gradyanın sönmesinin bir nedeni budur.",
   "tanh(a) = (e<sup>a</sup> − e<sup>−a</sup>) / (e<sup>a</sup> + e<sup>−a</sup>)<br>tanh′(a) = 1 − tanh²(a)",
   "tanh activation",
   "A soft limiter that squeezes very large or very small numbers into −1…+1 so the memory never overflows.",
   "tanh is an S-shaped curve: almost a straight line around 0, flattening against −1 and +1 at the ends. Its output is zero-centred, which helps learning. Where it flattens its derivative is near zero, one reason gradients vanish.",
   "tanh(a) = (e<sup>a</sup> − e<sup>−a</sup>) / (e<sup>a</sup> + e<sup>−a</sup>)<br>tanh′(a) = 1 − tanh²(a)")

_c("sigmoid",
   "Sigmoid (σ)",
   "Her sayıyı 0 ile 1 arasına çeviren bir ayar. 0 \"tamamen kapalı\", 1 \"tamamen açık\" demektir; kapılar bu yüzden sigmoid kullanır.",
   "σ, büyük pozitif sayıları 1'e, büyük negatifleri 0'a götürür; 0'da tam 0,5 verir. LSTM ve GRU kapılarında çıktı bir başka vektörle eleman eleman çarpıldığı için \"o bilginin yüzde kaçı geçsin\" anlamına gelir.",
   "σ(a) = 1 / (1 + e<sup>−a</sup>)<br>σ′(a) = σ(a)(1 − σ(a))",
   "Sigmoid (σ)",
   "Turns any number into something between 0 and 1. 0 means \"fully closed\", 1 \"fully open\", which is why gates use it.",
   "σ sends large positive numbers to 1, large negatives to 0 and gives exactly 0.5 at 0. In LSTM and GRU gates the output is multiplied element-wise with another vector, so it reads as \"what share of that information may pass\".",
   "σ(a) = 1 / (1 + e<sup>−a</sup>)<br>σ′(a) = σ(a)(1 − σ(a))")

_c("softmax",
   "Softmax ve tahmin",
   "Ağın her harfe verdiği puanları yüzdelere çevirir; toplamları %100 olur. En yüksek yüzdeye sahip harf ağın tahminidir.",
   "Softmax önce her puanın üstelini alır (hepsi pozitif olur, büyük puanlar daha da büyür), sonra toplamlarına böler. Böylece bir olasılık dağılımı elde edilir. Çubuklar bu dağılımı gösterir; altı çizili harf doğru cevaptır.",
   "p<sub>k</sub> = e<sup>z<sub>k</sub></sup> / Σ<sub>j</sub> e<sup>z<sub>j</sub></sup>, Σ p = 1",
   "Softmax and the prediction",
   "Turns the network's scores for each letter into percentages that add up to 100%. The letter with the highest percentage is the network's guess.",
   "Softmax exponentiates every score (all become positive, big scores grow more) and divides by their sum, giving a probability distribution. The bars show that distribution; the underlined letter is the correct answer.",
   "p<sub>k</sub> = e<sup>z<sub>k</sub></sup> / Σ<sub>j</sub> e<sup>z<sub>j</sub></sup>, Σ p = 1",
   ("loss",))

_c("loss",
   "Kayıp (loss)",
   "Ağın ne kadar yanıldığını ölçen tek bir sayı. Doğru harfe ne kadar az olasılık verdiyse kayıp o kadar büyür.",
   "Burada çapraz entropi kullanılır: her adımda doğru harfe verilen olasılığın logaritması alınır, eksi işaretiyle ortalaması bulunur. Eğitim, ağırlıkları bu sayıyı küçültecek yönde değiştirmektir. \"Rastgele ağırlıklar\" seçeneğiyle kaybın ne kadar büyüdüğünü görebilirsin.",
   "L = −(1/T) Σ<sub>t</sub> log p<sub>t</sub>[y<sub>t</sub>]",
   "Loss",
   "A single number measuring how wrong the network is. The less probability it gave the right letter, the bigger the loss.",
   "Cross-entropy is used: at each step take the log of the probability given to the correct letter and average it with a minus sign. Training means changing the weights to make this number smaller. Switch to \"random weights\" to see how large it gets.",
   "L = −(1/T) Σ<sub>t</sub> log p<sub>t</sub>[y<sub>t</sub>]")

_c("vanishing_gradient",
   "Kaybolan gradyan",
   "Uzun bir diziyi geriye doğru düzeltmeye çalışınca, düzeltme sinyali her adımda biraz daha zayıflar; baştaki harfler neredeyse hiç öğrenilemez.",
   "Geri yayılımda hata sinyali her adımda W<sub>hh</sub> ve tanh′ ile çarpılır. Bu çarpanlar 1'den küçükse sinyal üstel olarak söner, büyükse patlar. LSTM'nin hücre durumundaki toplama ve GRU'nun karışım kapısı, sinyalin neredeyse değişmeden geçebileceği bir yol açarak bu sorunu hafifletir.",
   "‖∂L/∂h<sub>0</sub>‖ ≈ ‖∂L/∂h<sub>T</sub>‖ · Π<sub>t</sub> ‖diag(1−h<sub>t</sub>²) W<sub>hh</sub>‖ → 0",
   "Vanishing gradient",
   "When you try to correct a long sequence backwards, the correction signal gets weaker at every step, so the first letters barely learn anything.",
   "During backpropagation the error signal is multiplied by W<sub>hh</sub> and tanh′ at every step. If these factors are below 1 the signal decays exponentially; above 1 it explodes. The LSTM's additive cell state and the GRU's mixing gate open a path where the signal passes almost unchanged.",
   "‖∂L/∂h<sub>0</sub>‖ ≈ ‖∂L/∂h<sub>T</sub>‖ · Π<sub>t</sub> ‖diag(1−h<sub>t</sub>²) W<sub>hh</sub>‖ → 0")

_c("concat",
   "Birleştirme [h, x]",
   "Eski hafıza ile yeni harf yan yana konur ve tek bir uzun liste olur; kapıların hepsi bu listeye bakarak karar verir.",
   "4 sayılık h<sub>t−1</sub> ile 5 sayılık x<sub>t</sub> uç uca eklenerek 9 sayılık bir vektör oluşur. Her kapının kendi ağırlık matrisi (4×9) bu vektörü okur. Böylece her kapı hem geçmişe hem şimdiye bakarak karar verir.",
   "v = [h<sub>t−1</sub>; x<sub>t</sub>] ∈ ℝ<sup>9</sup>",
   "Concatenation [h, x]",
   "The old memory and the new letter are put side by side into one long list; every gate looks at that list to decide.",
   "The 4-number h<sub>t−1</sub> and the 5-number x<sub>t</sub> are joined into a 9-number vector. Each gate has its own 4×9 weight matrix that reads it, so every gate decides by looking at both past and present.",
   "v = [h<sub>t−1</sub>; x<sub>t</sub>] ∈ ℝ<sup>9</sup>")

_c("hadamard",
   "Eleman eleman çarpma (⊙)",
   "İki listenin aynı sıradaki elemanları birbiriyle çarpılır. Kapı değeri 0 ise o bilgi silinir, 1 ise olduğu gibi geçer.",
   "Hadamard çarpımı matris çarpımı değildir: [a, b] ⊙ [c, d] = [ac, bd]. Kapılar bu sayede her bellek hücresini <b>ayrı ayrı</b> kontrol eder: birini tamamen tutarken diğerini silebilir.",
   "(u ⊙ v)<sub>k</sub> = u<sub>k</sub> · v<sub>k</sub>",
   "Element-wise product (⊙)",
   "Matching entries of two lists are multiplied. A gate value of 0 erases that piece of information, 1 lets it through untouched.",
   "The Hadamard product isn't a matrix product: [a, b] ⊙ [c, d] = [ac, bd]. This lets gates control each memory slot <b>separately</b>: keep one fully while erasing another.",
   "(u ⊙ v)<sub>k</sub> = u<sub>k</sub> · v<sub>k</sub>")

# ------------------------------------------------------------------ LSTM parts
_c("cell_state",
   "Hücre durumu (c)",
   "LSTM'nin uzun süreli not defteri. Üstteki düz çizgi boyunca akar; üzerinde yalnızca silme ve ekleme yapılır.",
   "c<sub>t</sub>, LSTM'nin asıl uzun süreli belleğidir. Önce unutma kapısıyla çarpılır (eski notların bir kısmı silinir), sonra giriş kapısı ile aday çarpımı eklenir (yeni notlar yazılır). Hiçbir aktivasyon fonksiyonundan geçmeden ilerlediği için bilgi ve gradyan uzun mesafe taşınabilir.",
   "c<sub>t</sub> = f ⊙ c<sub>t−1</sub> + i ⊙ c̃",
   "Cell state (c)",
   "The LSTM's long-term notebook. It flows along the straight line at the top; only erasing and adding touch it.",
   "c<sub>t</sub> is the LSTM's real long-term memory. First it is multiplied by the forget gate (some old notes erased), then input gate × candidate is added (new notes written). Since it passes through no activation function, information and gradients can travel a long way.",
   "c<sub>t</sub> = f ⊙ c<sub>t−1</sub> + i ⊙ c̃",
   ("forget_gate", "input_gate"))

_c("forget_gate",
   "Unutma kapısı (f)",
   "\"Eski notlarımdan hangilerini sileyim?\" sorusunun cevabı. 0'a yakın değerler siler, 1'e yakın değerler saklar.",
   "f, [h<sub>t−1</sub>, x<sub>t</sub>]'ye bakarak her bellek hücresi için 0–1 arası bir oran üretir ve c<sub>t−1</sub> ile eleman eleman çarpılır. Örneğin yeni bir cümle başladığında eski öznenin unutulması bu kapının işidir. Pratikte b<sub>f</sub> genelde pozitif başlatılır ki ağ başlangıçta hatırlamaya meyilli olsun.",
   "f = σ(W<sub>f</sub>·[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>f</sub>)",
   "Forget gate (f)",
   "The answer to \"which of my old notes should I erase?\". Values near 0 erase, values near 1 keep.",
   "f looks at [h<sub>t−1</sub>, x<sub>t</sub>], produces a 0–1 ratio per memory slot and is multiplied element-wise with c<sub>t−1</sub>. Forgetting the old subject when a new sentence starts is this gate's job. In practice b<sub>f</sub> is often initialised positive so the network starts out inclined to remember.",
   "f = σ(W<sub>f</sub>·[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>f</sub>)")

_c("input_gate",
   "Giriş kapısı (i)",
   "\"Yeni bilgiden ne kadarını deftere yazayım?\" sorusunun cevabı.",
   "i, aday vektör c̃'nin hangi hücrelere ne oranda yazılacağını belirler. Aday \"ne yazılacağını\", giriş kapısı \"ne kadar yazılacağını\" söyler; ikisinin çarpımı hücre durumuna eklenir.",
   "i = σ(W<sub>i</sub>·[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>i</sub>)",
   "Input gate (i)",
   "The answer to \"how much of the new information should I write into the notebook?\".",
   "i decides how strongly the candidate c̃ is written into each slot. The candidate says <i>what</i> to write, the input gate says <i>how much</i>; their product is added to the cell state.",
   "i = σ(W<sub>i</sub>·[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>i</sub>)",
   ("candidate",))

_c("candidate",
   "Aday bellek (c̃)",
   "Deftere yazılmaya aday yeni notlar. Ne yazılacağını bu belirler; yazılıp yazılmayacağını giriş kapısı.",
   "c̃, tanh ile −1…+1 arasında üretilir; yani bir hücreyi artırabilir ya da azaltabilir. Tek başına belleğe eklenmez, önce giriş kapısıyla süzülür.",
   "c̃ = tanh(W<sub>c</sub>·[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>c</sub>)",
   "Candidate memory (c̃)",
   "New notes proposed for the notebook. This decides what would be written; the input gate decides whether.",
   "c̃ comes out of tanh in −1…+1, so it can push a slot up or down. It is never added on its own; it is filtered by the input gate first.",
   "c̃ = tanh(W<sub>c</sub>·[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>c</sub>)")

_c("output_gate",
   "Çıkış kapısı (o)",
   "\"Defterdekilerden şimdi ne kadarını dışarı söyleyeyim?\" sorusunun cevabı. Defter gizli kalabilir, yalnızca bir kısmı h olarak dışarı çıkar.",
   "Hücre durumu önce tanh ile sıkıştırılır, sonra o ile çarpılarak gizli durum h<sub>t</sub> elde edilir. Böylece LSTM bir bilgiyi uzun süre saklayıp yalnızca gerektiğinde kullanabilir.",
   "o = σ(W<sub>o</sub>·[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>o</sub>)<br>h<sub>t</sub> = o ⊙ tanh(c<sub>t</sub>)",
   "Output gate (o)",
   "The answer to \"how much of the notebook should I say out loud now?\". The notebook can stay hidden; only part of it leaves as h.",
   "The cell state is squashed by tanh and multiplied by o to give the hidden state h<sub>t</sub>. This lets an LSTM keep something for a long time and use it only when needed.",
   "o = σ(W<sub>o</sub>·[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>o</sub>)<br>h<sub>t</sub> = o ⊙ tanh(c<sub>t</sub>)")

# ------------------------------------------------------------------ GRU parts
_c("reset_gate",
   "Reset kapısı (r)",
   "Yeni aday hesaplanırken \"geçmişe ne kadar bakayım?\" sorusunun cevabı. 0 ise geçmiş yok sayılır, sanki yeni bir başlangıçmış gibi.",
   "r, h<sub>t−1</sub> ile eleman eleman çarpılır ve sonuç yalnızca aday h̃ hesaplanırken kullanılır. Böylece ağ, geçmişle ilgisi olmayan yeni bir bölüm başladığında eski bilgiyi aday için görmezden gelebilir.",
   "r = σ(W<sub>r</sub>·[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>r</sub>)",
   "Reset gate (r)",
   "The answer to \"how much of the past should I look at\" while computing the new candidate. 0 ignores the past as if starting fresh.",
   "r is multiplied element-wise with h<sub>t−1</sub> and the result is used only to compute the candidate h̃. This lets the network ignore old information for the candidate when an unrelated new part begins.",
   "r = σ(W<sub>r</sub>·[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>r</sub>)")

_c("update_gate",
   "Update kapısı (z)",
   "Eski hafıza ile yeni aday arasında bir sürgü: 0'da eskisi aynen kalır, 1'de tamamen yenisi alınır.",
   "z, LSTM'deki unutma ve giriş kapılarının işini tek başına yapar: (1 − z) eskiden ne kadar tutulacağını, z yeniden ne kadar alınacağını söyler. İkisi toplamda her zaman 1'dir; bu yüzden bellek ne taşar ne de söner.",
   "z = σ(W<sub>z</sub>·[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>z</sub>)",
   "Update gate (z)",
   "A slider between the old memory and the new candidate: at 0 the old stays as it is, at 1 the new one replaces it.",
   "z does the work of the LSTM's forget and input gates on its own: (1 − z) is how much of the old is kept, z how much of the new is taken. They always add up to 1, so the memory neither overflows nor dies out.",
   "z = σ(W<sub>z</sub>·[h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>z</sub>)",
   ("gru_mix",))

_c("gru_candidate",
   "GRU adayı (h̃)",
   "Yeni durum için bir öneri. Reset kapısının süzdüğü geçmiş ile yeni harf birlikte okunarak hesaplanır.",
   "h̃, LSTM'deki c̃'ye benzer ama geçmiş doğrudan değil, r ⊙ h<sub>t−1</sub> olarak girer. Sonuç tanh ile −1…+1 aralığındadır.",
   "h̃ = tanh(W<sub>h</sub>·[r ⊙ h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>h</sub>)",
   "GRU candidate (h̃)",
   "A proposal for the new state, computed from the reset-filtered past together with the new letter.",
   "h̃ is like the LSTM's c̃, but the past enters as r ⊙ h<sub>t−1</sub> instead of directly. The result is in −1…+1 because of tanh.",
   "h̃ = tanh(W<sub>h</sub>·[r ⊙ h<sub>t−1</sub>, x<sub>t</sub>] + b<sub>h</sub>)")

_c("gru_mix",
   "Karışım: yeni gizli durum",
   "Eski hafızanın bir kısmı ile yeni önerinin bir kısmı toplanır. Oranı update kapısı belirler.",
   "Her bellek hücresi için ayrı bir oran vardır: bir hücre neredeyse hiç değişmezken (z ≈ 0) bir diğeri tamamen yenilenebilir (z ≈ 1). Bu doğrusal karışım, gradyanın (1 − z) yolu üzerinden geriye sönmeden akmasını sağlar.",
   "h<sub>t</sub> = (1 − z) ⊙ h<sub>t−1</sub> + z ⊙ h̃",
   "Mix: the new hidden state",
   "Part of the old memory and part of the new proposal are added. The update gate sets the ratio.",
   "Each memory slot has its own ratio: one may barely change (z ≈ 0) while another is fully renewed (z ≈ 1). This linear mix lets gradients flow back through the (1 − z) path without fading.",
   "h<sub>t</sub> = (1 − z) ⊙ h<sub>t−1</sub> + z ⊙ h̃")

# ------------------------------------------------------------------ CNN parts
_c("input_image",
   "Girdi görüntüsü",
   "8×8 piksellik küçük bir resim. Beyaz kareler 1, koyu kareler 0 değerindedir.",
   "Gerçek CNN'ler yüzlerce piksellik renkli görüntülerle çalışır (her renk bir kanal). Burada her şeyin görülebilmesi için tek kanallı, 8×8'lik bir görüntü kullanılıyor: dikey çizgi, yatay çizgi ya da artı işareti.",
   "x ∈ {0, 1}<sup>8×8</sup>",
   "Input image",
   "A tiny 8×8 picture. Light squares are 1, dark squares are 0.",
   "Real CNNs work on colour images with hundreds of pixels per side (one channel per colour). Here a single-channel 8×8 image is used so everything stays visible: a vertical bar, a horizontal bar or a plus sign.",
   "x ∈ {0, 1}<sup>8×8</sup>")

_c("kernel",
   "Çekirdek / filtre (K)",
   "Belirli bir deseni arayan küçük bir şablon. Biri dikey çizgi, diğeri yatay çizgi arar.",
   "Çekirdek 3×3'lük bir ağırlık matrisidir. Ortadaki sütunu pozitif, yanları negatif olan çekirdek, ortası parlak kenarları koyu olan dikey çizgilere güçlü tepki verir. Gerçek ağlarda bu değerler eğitimle öğrenilir; burada ne aradıkları açıkça görülsün diye elle verildi.",
   "K<sub>1</sub> = [[−1, 2, −1], [−1, 2, −1], [−1, 2, −1]]<br>K<sub>2</sub> = K<sub>1</sub><sup>T</sup>",
   "Kernel / filter (K)",
   "A small template looking for one pattern. One looks for vertical lines, the other for horizontal ones.",
   "A kernel is a 3×3 weight matrix. One with a positive middle column and negative sides reacts strongly to vertical lines that are bright in the middle and dark at the edges. In real networks these values are learned; here they are set by hand so it is obvious what they look for.",
   "K<sub>1</sub> = [[−1, 2, −1], [−1, 2, −1], [−1, 2, −1]]<br>K<sub>2</sub> = K<sub>1</sub><sup>T</sup>")

_c("convolution",
   "Evrişim (convolution)",
   "Şablonu resmin bir köşesine koy, üst üste gelen sayıları çarp ve hepsini topla. Sonra şablonu bir kare kaydır ve tekrarla.",
   "Pencere 8×8 görüntü üzerinde 1'er adımla (stride = 1) kayar ve 6×6 = 36 konumda durur. Her konumda 9 çarpım yapılır ve toplanır; sonuç özellik haritasının ilgili kutusuna yazılır. Aynı çekirdeğin her yerde kullanılmasına <b>ağırlık paylaşımı</b> denir ve CNN'i az parametreli kılar.",
   "F[r, c] = Σ<sub>i=0..2</sub> Σ<sub>j=0..2</sub> x[r+i, c+j] · K[i, j]<br>boyut: (8 − 3)/1 + 1 = 6",
   "Convolution",
   "Place the template on one corner of the image, multiply the overlapping numbers and add them all up. Then slide one square and repeat.",
   "The window slides over the 8×8 image with stride 1 and stops at 6×6 = 36 positions. At each one 9 products are summed and written into the feature map. Using the same kernel everywhere is <b>weight sharing</b>, which keeps CNNs small.",
   "F[r, c] = Σ<sub>i=0..2</sub> Σ<sub>j=0..2</sub> x[r+i, c+j] · K[i, j]<br>size: (8 − 3)/1 + 1 = 6",
   ("kernel", "feature_map"))

_c("receptive_field",
   "Alıcı alan (pencere)",
   "Şu anda şablonun baktığı 3×3'lük bölge. Çıkıştaki bir kutu, girdideki yalnızca bu 9 pikseli \"görür\".",
   "Katmanlar üst üste eklendikçe her nöronun gördüğü bölge büyür: pooling'den sonraki bir kutu girdide 4×4'lük bir alanı temsil eder. Derin ağlarda son katmanlar neredeyse bütün görüntüyü görür.",
   "pencere = x[r:r+3, c:c+3]",
   "Receptive field (window)",
   "The 3×3 region the template is looking at right now. One output box \"sees\" only these 9 input pixels.",
   "As layers stack, the region each neuron sees grows: a box after pooling stands for a 4×4 area of the input. In deep networks the last layers see almost the whole image.",
   "window = x[r:r+3, c:c+3]")

_c("feature_map",
   "Özellik haritası (F)",
   "Şablonun resmin her yerinde ne kadar \"eşleştiğini\" gösteren yeni bir resim. Parlak yerler güçlü eşleşmedir.",
   "Her çekirdek kendi haritasını üretir; burada 2 çekirdek → 2 harita (6×6). Pozitif büyük değerler desenin bulunduğu yerleri, negatif değerler zıt desenleri gösterir. Isı rengi: amber pozitif, turkuaz negatif.",
   "F<sub>k</sub> ∈ ℝ<sup>6×6</sup>, k = 1, 2",
   "Feature map (F)",
   "A new picture showing how strongly the template \"matched\" at every spot. Bright spots are strong matches.",
   "Each kernel produces its own map: 2 kernels → 2 maps (6×6) here. Large positive values mark where the pattern is, negatives mark the opposite pattern. Heat colours: amber positive, teal negative.",
   "F<sub>k</sub> ∈ ℝ<sup>6×6</sup>, k = 1, 2")

_c("relu",
   "ReLU",
   "Negatif sayıları sıfır yapar, pozitifleri olduğu gibi bırakır. \"Desen burada yoksa sus\" demektir.",
   "ReLU en yaygın aktivasyondur: hesaplaması çok ucuzdur ve pozitif bölgede türevi 1 olduğu için gradyan sönmez. Doğrusal olmayan bu adım olmasa, üst üste katmanlar tek bir doğrusal katmandan farksız olurdu.",
   "ReLU(a) = max(0, a)",
   "ReLU",
   "Sets negative numbers to zero and leaves positives as they are: \"stay quiet if the pattern isn't here\".",
   "ReLU is the most common activation: very cheap, and its derivative is 1 on the positive side so gradients don't fade. Without this non-linear step, stacked layers would be no better than a single linear layer.",
   "ReLU(a) = max(0, a)")

_c("maxpool",
   "Max-pooling",
   "Haritayı 2×2'lik bloklara böl ve her bloktan yalnızca en büyük sayıyı al. Resim yarıya küçülür ama önemli bilgi kalır.",
   "Pooling boyutu küçültür (6×6 → 3×3), hesap yükünü azaltır ve küçük kaymalara karşı dayanıklılık kazandırır: çizgi bir piksel kaysa da aynı blokta kaldığı sürece sonuç değişmez. Seçilen en büyük değer ekranda işaretlenir.",
   "P[r, c] = max<sub>i,j∈{0,1}</sub> R[2r+i, 2c+j]",
   "Max-pooling",
   "Cut the map into 2×2 blocks and keep only the largest number of each block. The picture halves but the important information stays.",
   "Pooling shrinks the map (6×6 → 3×3), cuts computation and adds tolerance to small shifts: if a line moves by one pixel but stays in the same block, the result doesn't change. The chosen maximum is marked on screen.",
   "P[r, c] = max<sub>i,j∈{0,1}</sub> R[2r+i, 2c+j]")

_c("flatten",
   "Düzleştirme (flatten)",
   "İki küçük 3×3 haritayı satır satır açıp tek bir uzun listeye dizer.",
   "Yoğun katman ızgara bilmez, yalnızca vektör bilir. 2 × 3 × 3 = 18 sayı sırayla dizilir. Konum bilgisi artık sıraya gömülüdür.",
   "v = [P<sub>1</sub>[0,0], P<sub>1</sub>[0,1], …, P<sub>2</sub>[2,2]] ∈ ℝ<sup>18</sup>",
   "Flatten",
   "Unrolls the two small 3×3 maps row by row into one long list.",
   "A dense layer knows no grid, only vectors. 2 × 3 × 3 = 18 numbers are laid out in order; position is now encoded in the ordering.",
   "v = [P<sub>1</sub>[0,0], P<sub>1</sub>[0,1], …, P<sub>2</sub>[2,2]] ∈ ℝ<sup>18</sup>")

_c("dense",
   "Yoğun (tam bağlı) katman",
   "Listedeki her sayı her sınıfa oy verir; bazı oylar artı, bazıları eksidir. En çok oyu alan sınıf kazanır.",
   "Her çıkış nöronu 18 girdinin tamamına bağlıdır (3 × 18 ağırlık + 3 sapma). Bu ağırlıklar eğitimle öğrenildi: örneğin \"dikey\" sınıfı, dikey çekirdeğin haritasından gelen büyük değerlere pozitif ağırlık verir.",
   "z = W·v + b, W ∈ ℝ<sup>3×18</sup>",
   "Dense (fully connected) layer",
   "Every number in the list votes for every class, some votes positive, some negative. The class with the most votes wins.",
   "Each output neuron connects to all 18 inputs (3 × 18 weights + 3 biases). These weights were learned: the \"vertical\" class, for instance, puts positive weight on large values from the vertical kernel's map.",
   "z = W·v + b, W ∈ ℝ<sup>3×18</sup>",
   ("softmax",))

# ------------------------------------------------------------------ learning and attention
_c("backprop",
   "Geri yayılım (BPTT)",
   "Ağ yanılınca hatanın suçu geriye doğru paylaştırılır: her ara değer, hataya ne kadar katkı yaptığını gösteren bir \"düzeltme sinyali\" alır. Ağırlıklar bu sinyale göre ayarlanır.",
   "Kaybın her hücreye göre türevi zincir kuralıyla sondan başa doğru hesaplanır. Tekrarlayan ağlarda bu, zamanda geriye doğru yapılır (BPTT): ∂L/∂h<sub>t</sub>, hem o adımın çıktısından hem de bir sonraki adımdan gelen sinyalin toplamıdır. Mor çubuklar her adıma ulaşan sinyalin büyüklüğünü (norm) gösterir; başa doğru küçülüyorsa gradyan sönüyordur.",
   "∂L/∂h<sub>t</sub> = W<sub>hy</sub><sup>T</sup>(p<sub>t</sub> − y<sub>t</sub>) + (∂h<sub>t+1</sub>/∂h<sub>t</sub>)<sup>T</sup> ∂L/∂h<sub>t+1</sub><br>W ← W − η · ∂L/∂W",
   "Backpropagation (BPTT)",
   "When the network is wrong, the blame is passed backwards: every intermediate value gets a \"correction signal\" saying how much it contributed to the error. The weights are adjusted along that signal.",
   "The derivative of the loss with respect to every value is computed from the end to the start with the chain rule. In recurrent networks this runs backwards in time (BPTT): ∂L/∂h<sub>t</sub> is the sum of the signal from that step's output and the signal coming back from the next step. The violet bars show the size (norm) of the signal reaching each step; if they shrink towards the start, the gradient is vanishing.",
   "∂L/∂h<sub>t</sub> = W<sub>hy</sub><sup>T</sup>(p<sub>t</sub> − y<sub>t</sub>) + (∂h<sub>t+1</sub>/∂h<sub>t</sub>)<sup>T</sup> ∂L/∂h<sub>t+1</sub><br>W ← W − η · ∂L/∂W",
   ("vanishing_gradient", "loss", "training"))

_c("training",
   "Eğitim",
   "Ağa aynı kelimeyi tekrar tekrar gösterip her seferinde ağırlıkları biraz düzeltmek. Kayıp eğrisi aşağı indikçe ağ öğreniyor demektir.",
   "Her adımda kayıp hesaplanır, geri yayılımla tüm ağırlıkların gradyanı bulunur ve ağırlıklar gradyanın tersi yönünde küçük bir adım atar. neurz Adam yöntemini kullanır: her ağırlık için gradyanın hareketli ortalamasını ve büyüklüğünü tutarak adım boyunu kendisi ayarlar. Öğrenme oranı η çok büyükse kayıp zıplar, çok küçükse yavaş iner.",
   "m ← β₁m + (1−β₁)g, v ← β₂v + (1−β₂)g²<br>W ← W − η · m̂ / (√v̂ + ε)",
   "Training",
   "Showing the network the same word again and again and nudging the weights a little each time. As the loss curve goes down, the network is learning.",
   "Each step computes the loss, finds the gradient of every weight by backpropagation and moves the weights a small step against it. neurz uses Adam: it keeps a running average of each weight's gradient and of its size, and sets the step size itself. If the learning rate η is too large the loss jumps around; too small and it falls slowly.",
   "m ← β₁m + (1−β₁)g, v ← β₂v + (1−β₂)g²<br>W ← W − η · m̂ / (√v̂ + ε)")

_c("attention",
   "Dikkat (self-attention)",
   "Her harf, önceki harflerin hepsine bakar ve \"şu an en çok hangisi işime yarar?\" diye sorar. Cevaba göre onlardan bilgi toplar. Hafıza bir vektörde sıkışmaz; geçmişin tamamı her an erişilebilir.",
   "Transformer'ların temel parçası. Her konum bir sorgu (q), bir anahtar (k) ve bir değer (v) vektörü üretir. Sorgunun her anahtarla benzerliği puanlanır, softmax ile ağırlığa çevrilir ve değerlerin ağırlıklı toplamı alınır. Nedensel maske gelecekteki harflere bakmayı yasaklar. RNN'in aksine adımlar birbirini beklemez, paralel hesaplanabilir.",
   "A = softmax(QK<sup>T</sup>/√d + M)<br>O = A·V",
   "Attention (self-attention)",
   "Every letter looks at all the letters before it and asks \"which one helps me most right now?\", then gathers information from them accordingly. Memory isn't squeezed into one vector; the whole past stays reachable.",
   "The core of Transformers. Every position makes a query (q), a key (k) and a value (v). The query is scored against every key, the scores become weights through softmax and the values are summed with those weights. A causal mask forbids looking at future letters. Unlike an RNN the steps don't wait for each other and can be computed in parallel.",
   "A = softmax(QK<sup>T</sup>/√d + M)<br>O = A·V",
   ("qkv", "attention_scores", "attention_weights", "attention_mix"))

_c("embedding",
   "Gömme + konum (x = E + P)",
   "Her harf için öğrenilmiş küçük bir sayı listesi alınır ve harfin kaçıncı sırada olduğunu anlatan bir liste daha eklenir. Böylece ağ hem harfi hem yerini bilir.",
   "Dikkat mekanizması sırayı kendiliğinden bilmez; bu yüzden harf gömmesine (E'nin bir satırı) bir konum vektörü P[t] eklenir. İkisi de eğitimle öğrenilir.",
   "x<sub>t</sub> = E<sup>T</sup>·onehot(c<sub>t</sub>) + P[t] ∈ ℝ<sup>d</sup>",
   "Embedding + position (x = E + P)",
   "Each letter gets a small learned list of numbers, plus another list that tells where in the word it is. So the network knows both the letter and its place.",
   "Attention doesn't know order by itself, so a position vector P[t] is added to the letter embedding (a row of E). Both are learned.",
   "x<sub>t</sub> = E<sup>T</sup>·onehot(c<sub>t</sub>) + P[t] ∈ ℝ<sup>d</sup>")

_c("qkv",
   "Sorgu, anahtar, değer (q, k, v)",
   "Her harf üç şey hazırlar: ne aradığı (sorgu), kendini nasıl tanıttığı (anahtar) ve bulunursa ne vereceği (değer).",
   "Üçü de aynı x<sub>t</sub>'den, üç ayrı ağırlık matrisiyle üretilir. Sorgu ile anahtarın iç çarpımı ne kadar büyükse o harf o kadar ilgili sayılır; aktarılan bilgi ise değer vektörüdür.",
   "q<sub>t</sub> = W<sub>q</sub>x<sub>t</sub>, k<sub>t</sub> = W<sub>k</sub>x<sub>t</sub>, v<sub>t</sub> = W<sub>v</sub>x<sub>t</sub>",
   "Query, key, value (q, k, v)",
   "Every letter prepares three things: what it is looking for (query), how it introduces itself (key) and what it hands over if chosen (value).",
   "All three come from the same x<sub>t</sub> through three different weight matrices. The larger the dot product of a query and a key, the more relevant that letter is; what flows over is the value vector.",
   "q<sub>t</sub> = W<sub>q</sub>x<sub>t</sub>, k<sub>t</sub> = W<sub>k</sub>x<sub>t</sub>, v<sub>t</sub> = W<sub>v</sub>x<sub>t</sub>")

_c("attention_scores",
   "Dikkat puanları",
   "Şimdiki harfin sorgusu, önceki her harfin anahtarıyla karşılaştırılır; benzerlik ne kadar büyükse puan o kadar yüksek.",
   "Puan bir iç çarpımdır ve √d'ye bölünür ki boyut büyüdükçe değerler aşırı büyümesin. Gelecekteki konumlar maskelenir (−∞), yani hiç seçilemez.",
   "s<sub>t,j</sub> = q<sub>t</sub>·k<sub>j</sub> / √d, j ≤ t",
   "Attention scores",
   "The current letter's query is compared with the key of every earlier letter; the more alike, the higher the score.",
   "A score is a dot product divided by √d so values don't explode as the dimension grows. Future positions are masked (−∞) and can never be chosen.",
   "s<sub>t,j</sub> = q<sub>t</sub>·k<sub>j</sub> / √d, j ≤ t")

_c("attention_weights",
   "Dikkat ağırlıkları (A)",
   "Puanlar yüzdeye çevrilir: şimdiki harf dikkatinin yüzde kaçını hangi harfe vereceğine karar verir. Ortadaki tablo bunu gösterir.",
   "A matrisinin her satırı bir olasılık dağılımıdır (toplam 1). t. satır, t. harfin geçmişe nasıl baktığını gösterir. Köşegenin üstü boştur, çünkü gelecek görülmez.",
   "a<sub>t,j</sub> = e<sup>s<sub>t,j</sub></sup> / Σ<sub>i≤t</sub> e<sup>s<sub>t,i</sub></sup>",
   "Attention weights (A)",
   "The scores become percentages: the current letter decides what share of its attention goes to which letter. The table in the middle shows it.",
   "Every row of A is a probability distribution (it sums to 1). Row t shows how letter t looks at the past. Above the diagonal is empty because the future can't be seen.",
   "a<sub>t,j</sub> = e<sup>s<sub>t,j</sub></sup> / Σ<sub>i≤t</sub> e<sup>s<sub>t,i</sub></sup>")

_c("attention_mix",
   "Ağırlıklı toplam (o)",
   "Seçilen harflerin değerleri, aldıkları dikkat oranında karıştırılır; sonuç şimdiki harfin yeni bilgisidir.",
   "o<sub>t</sub>, değer vektörlerinin dikkat ağırlıklarıyla toplamıdır. Bu örnekte x<sub>t</sub> de eklenir (artık bağlantı) ve sonuç çıkış katmanına gider.",
   "o<sub>t</sub> = Σ<sub>j≤t</sub> a<sub>t,j</sub> v<sub>j</sub>,  y<sub>t</sub> = softmax(W<sub>o</sub>(o<sub>t</sub> + x<sub>t</sub>) + b)",
   "Weighted sum (o)",
   "The values of the chosen letters are mixed in proportion to the attention they got; the result is the current letter's new information.",
   "o<sub>t</sub> is the sum of the value vectors weighted by attention. Here x<sub>t</sub> is added too (a residual connection) and the result goes to the output layer.",
   "o<sub>t</sub> = Σ<sub>j≤t</sub> a<sub>t,j</sub> v<sub>j</sub>,  y<sub>t</sub> = softmax(W<sub>o</sub>(o<sub>t</sub> + x<sub>t</sub>) + b)")

_c("compare",
   "Karşılaştırma",
   "Aynı kelimeyi dört ağa verip yan yana bakmak: hangisi doğru harfe ne kadar emin, hafızaları nasıl değişiyor, geri yayılım sinyali başa kadar ulaşıyor mu?",
   "Her satır bir model: doğru harfin olasılığı adım adım, gizli durumun ısı haritası ve (RNN/LSTM/GRU için) her adıma geri ulaşan gradyanın büyüklüğü. Uzun bir kelime yazıp rastgele ağırlıklarla eğitince RNN'in başta zorlandığını, LSTM ve GRU'nun gradyanı daha iyi taşıdığını görebilirsin.",
   "L = −(1/T) Σ log p<sub>t</sub>[y<sub>t</sub>]",
   "Comparison",
   "Giving the same word to four networks and looking side by side: how sure is each about the right letter, how does its memory change, does the backpropagation signal reach the start?",
   "Every row is one model: the probability of the right letter step by step, a heat map of the hidden state and (for RNN/LSTM/GRU) the size of the gradient reaching back to each step. Type a long word and train from random weights to see the RNN struggle at the start while LSTM and GRU carry the gradient further.",
   "L = −(1/T) Σ log p<sub>t</sub>[y<sub>t</sub>]",
   ("vanishing_gradient", "rnn", "lstm", "gru", "attention"))

_c("draw_input",
   "Kendi çizimin",
   "8×8 ızgaraya tıklayarak kendi resmini çiz; ağ onu dikey, yatay ya da artı olarak sınıflandırmaya çalışır.",
   "Ağ yalnızca üç desen gördü. Çapraz bir çizgi ya da rastgele noktalar çizersen olasılıkların nasıl dağıldığına bak: ağ bilmediği bir şeyi de mutlaka bu üç sınıftan birine koyar. Bu, sınıflandırıcıların temel bir sınırıdır.",
   "x ∈ {0,1}<sup>8×8</sup> → p ∈ Δ<sup>3</sup>",
   "Your own drawing",
   "Click the 8×8 grid to draw your own picture; the network tries to classify it as vertical, horizontal or plus.",
   "The network has only seen three patterns. Draw a diagonal line or random dots and watch the probabilities: it will still put anything unknown into one of its three classes, a basic limit of classifiers.",
   "x ∈ {0,1}<sup>8×8</sup> → p ∈ Δ<sup>3</sup>")



def get(key: str, lang: str = "tr") -> dict[str, str]:
    """Concept text in ``lang``; other languages take their translated parts from the
    locale file and fall back to English for the rest (``fallback`` tells which)."""
    entry = G.get(key)
    if entry is None:
        raise KeyError(key)
    if lang in entry:
        return dict(entry[lang], fallback=False)
    from .i18n import locale
    loc = locale(lang).get("concepts", {}).get(key, {})
    out = dict(entry["en"])
    missing = False
    for f in ("title", "simple", "detail"):
        if loc.get(f):
            out[f] = loc[f]
        elif f != "title":
            missing = True
    out["fallback"] = missing
    return out


def related(key: str) -> list[str]:
    return list(G.get(key, {}).get("related", []))


def keys() -> list[str]:
    return list(G)
