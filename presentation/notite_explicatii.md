# Notițe: explicații pentru întrebări

Răspunsuri la două întrebări care pot apărea la prezentare.

## 1. Ce este perceptual loss

Perceptual loss este un termen în plus în funcția de pierdere a generatorului. El compară imaginile generate cu cele reale după caracteristicile lor vizuale, nu pixel cu pixel.

### Cum funcționează în proiect (`animegan/perceptual.py`)

1. Se folosește o rețea gata antrenată, **VGG16**, antrenată pe ImageNet. Această rețea nu se antrenează, ci doar extrage caracteristici.
2. Un batch de imagini reale și un batch de imagini generate trec prin VGG16. Din trei straturi ale ei (relu1_2, relu2_2, relu3_3) se iau hărțile de caracteristici. Acestea arată unde apar margini, contururi, texturi și linii, de exemplu conturul ochilor sau firele de păr.
3. Pentru fiecare poziție din imagine se calculează **media** și **abaterea standard** a acestor caracteristici pe tot batch-ul, o dată pentru imaginile reale și o dată pentru cele generate.
4. Pierderea este diferența (eroarea pătratică medie) dintre aceste statistici. Cu cât imaginile generate au statistici mai apropiate de cele reale, cu atât pierderea e mai mică.
5. Generatorul primește acest termen pe lângă pierderea obișnuită de GAN, cu ponderea 1 (`--perceptual_weight 1.0`). Aceasta este rularea `stylegan_perc`.

### De ce statistici și nu o comparație directă

Perceptual loss-ul clasic (Johnson et al., 2016) compară o imagine generată cu imaginea ei țintă. Aici generatorul pornește de la numere aleatoare, deci nu există o imagine reală pereche cu care să fie comparată. De aceea se compară statisticile pe tot batch-ul. Metoda funcționează pentru că fețele din dataset sunt aproximativ aliniate, deci ochii și contururile apar cam în aceleași locuri.

### Rezultate

| | `stylegan` | `stylegan_perc` |
|---|---|---|
| FID (mai mic e mai bine) | 37,4 | **28,0** |
| Precision (cât de realiste sunt fețele) | 0,478 | **0,522** |
| Recall (cât de variate sunt fețele) | **0,058** | 0,040 |
| Sharpness (claritate) | **0,136** | 0,120 |
| Timp de antrenare | 3,2 h | 3,6 h |

Fețele ies mai realiste și FID-ul este cel mai bun dintre toate modelele. În schimb, varietatea scade puțin și antrenarea durează mai mult, pentru că VGG16 rulează pe fiecare batch. Ideea inițială era că imaginile vor ieși mai clare, dar scorul de claritate a scăzut. Lucrarea spune asta explicit.

**Frază pentru prezentare:** „Perceptual loss compară imaginile generate cu cele reale prin ochii unei alte rețele, VGG16, adică după contururi și texturi, nu pixel cu pixel.”

## 2. Cum se validează imaginile generate

Nu există un „răspuns corect” pentru o față generată. De aceea nu se verifică fiecare imagine în parte, ci se compară **grupul de imagini generate cu grupul de imagini reale**.

### Pasul 1: alegerea imaginilor (`animegan/metrics.py`)

- **10.000 de imagini reale**, alese la întâmplare din cele 21.551 de fețe unice. Duplicatele sunt scoase, ca aceeași față să nu fie numărată de două ori.
- **10.000 de imagini generate** de fiecare model, cu același seed (123) pentru toate modelele, ca comparația să fie corectă.

### Pasul 2: transformarea fiecărei imagini într-un vector de numere

- Fiecare imagine trece printr-o rețea gata antrenată, **Inception-v3**, care scoate 2048 de numere.
- Aceste numere descriu ce se vede în imagine (forme, texturi, culori), nu pixelii.

### Pasul 3: compararea celor două grupuri

| Măsură | Ce compară | Cum se citește |
|---|---|---|
| **FID** | media și variația vectorilor reali față de cei generați | mai mic = imaginile generate seamănă mai mult cu cele reale. Este scorul principal. |
| **KID** | același lucru, cu altă formulă, mai sigură pe eșantioane mici; calculat pe 100 de subseturi de câte 1.000 de imagini | mai mic = mai bine; are și o abatere standard, care arată cât de sigur e rezultatul |
| **Precision** | ce procent din imaginile generate cad „printre” imaginile reale | mai mare = fețe mai realiste |
| **Recall** | ce procent din imaginile reale sunt acoperite de cele generate | mai mare = fețe mai variate |

Precision și recall folosesc cei mai apropiați 3 vecini ai fiecărui vector.

### Pasul 4: claritatea

- **Sharpness** nu compară cu imaginile reale. Măsoară cât de multe margini și detalii fine are fiecare imagine (varianța Laplacianului).
- Este folosit doar ca să compare modelele între ele, la perceptual loss.

### Pasul 5: verificarea vizuală

- **Aceleași numere aleatoare pentru toate modelele** (slide-ul „Same random numbers, four models”), ca diferența să se vadă cu ochiul liber.
- **Aceleași numere aleatoare după epocile 1, 8, 16 și 30**, ca să se vadă cum învață modelul.
- **Curbele de loss**, ca să se verifice că antrenarea nu s-a stricat. Un semn ar fi mode collapse, adică generatorul produce mereu aceeași față.

### De ce nu există un set de validare ca la clasificare

La clasificare se compară ce a prezis modelul cu eticheta corectă. Un GAN nu are etichete și nici o imagine corectă pentru fiecare ieșire. Singurul lucru care se poate verifica este dacă imaginile generate, luate împreună, arată ca imaginile reale luate împreună. Exact asta măsoară FID, KID, precision și recall.

### Rezultate pe scurt

StyleGAN are FID 37,4, față de 50,3 la modelul de bază. Cu perceptual loss ajunge la 28,0. Recall-ul este mic la toate modelele (sub 0,07), deci fețele sunt realiste, dar nu foarte variate. Aceasta este una dintre limitele din concluzii.

**Frază pentru prezentare:** „Nu pot verifica o singură față, așa că compar 10.000 de fețe generate cu 10.000 de fețe reale, prin caracteristicile extrase de o rețea Inception. Cu cât cele două grupuri seamănă mai mult, cu atât FID-ul e mai mic.”
