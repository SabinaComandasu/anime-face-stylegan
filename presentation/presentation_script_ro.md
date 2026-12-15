# Scriptul prezentării (română)

## Slide 1: Anime Character Generation with a StyleGAN-inspired GAN

- Proiectul meu este despre generarea de personaje anime cu un GAN inspirat din StyleGAN.
- Toate fețele pe care le vedeți aici au fost generate de modelul meu, deci niciunul dintre aceste personaje nu există în realitate.
- O să încep cu felul în care am lucrat și cu partea interactivă, Chibi Studio, pe care v-o arăt live. Apoi vă spun cât a durat antrenarea, vă explic pe scurt ideea și trec prin cod în ordinea din notebook.

## Slide 2: Why a Jupyter notebook
*HOW I WORKED*

- Prima dată am lucrat pe Google Colab, dar acolo mi s-au terminat destul de repede resursele gratuite de GPU.
- Așa că m-am mutat pe Kaggle și am continuat antrenarea acolo, dar și pe Kaggle mi s-au terminat resursele, pentru că modelele au rulat foarte mult timp.
- Într-un final, când aveam deja datele și rezultatele, m-am mutat în Jupyter, local.
- Jupyter m-a ajutat pentru că totul stă într-un singur fișier: codul, rezultatele și explicațiile, în ordinea în care am făcut experimentul.
- Puteam să rulez doar o parte și să refac doar ce era nevoie, fără să antrenez totul de la capăt.
- Și e ușor de distribuit, printr-un singur link public, cum cerea și tema.

## Slide 3: Chibi Studio: live demo
*THE INTERACTIVE PART*

> În notebook: `anime_face_results.ipynb` → **8 Chibi Studio**

- Modelul antrenat l-am folosit apoi, în secțiunea 8 din notebook, ca să fac Chibi Studio, care este partea interactivă a proiectului: o aplicație web în care oricine poate crea și modifica fețe anime.
- Alegi o față după un număr, numit seed, și o poți edita: schimbi părul, culorile și poziția din slidere.
- Poți amesteca fața cu o a doua față, de la care împrumuți poziția sau culorile.
- Poți face un morph, adică o animație în care o față se transformă în alta, și o descarci ca GIF.
- Iar fața o poți păstra: o descarci, o salvezi în colecție sau o trimiți printr-un link care o recreează exact.
- Hai să vă arăt live.
- [Demo: seed 31, apasă Surprise me, mută Hair color, împrumută Colors de la fața B, deschide Morph și fă o animație.]

## Slide 4: Started on Colab, finished on Kaggle
*HOW I GOT THE RESULTS*

- Aici se vede mai exact cum am lucrat. Pe Colab, notebook-ul salva un checkpoint în Google Drive după fiecare epocă, așa că atunci când s-a terminat GPU-ul, modelul principal era la epoca 25 din 30, iar cel mic la epoca 20.
- Am urcat checkpoint-urile pe Kaggle și de acolo fiecare model a continuat exact de unde rămăsese. Tot pe Kaggle am rulat și evaluarea.
- Am ales Kaggle pentru că dă ore gratuite de GPU în fiecare săptămână și rulează și fără un browser deschis.
- În grafic, portocaliu înseamnă Colab, iar turcoaz înseamnă Kaggle.

## Slide 5: 8.6 hours of GPU training
*HOW LONG IT TOOK*

> În notebook: `anime_face_results.ipynb` → **3.1 Training time**

- Antrenarea celor 4 modele, câte 30 de epoci fiecare, a durat în total 8,6 ore de GPU.
- DCGAN-ul de bază a mers repede, în 26 de minute. Modelul principal a avut nevoie de 3,2 ore, iar varianta mică de 1,4 ore.
- Cel mai mult a durat varianta cu perceptual loss, 3,6 ore, pentru că pe fiecare batch rulează și o a doua rețea, VGG16.

## Slide 6: A GAN: two networks compete
*OVERVIEW*

- Pe scurt, un GAN are două rețele care se antrenează una împotriva celeilalte.
- Generatorul primește 256 de numere aleatoare și face din ele o imagine.
- Discriminatorul primește fie o față reală din dataset, fie una generată, și încearcă să-și dea seama cât de probabil e ca imaginea să fie reală.
- Discriminatorul învață să prindă imaginile false, iar generatorul învață să-l păcălească, așa că amândouă devin tot mai bune.
- La final păstrez doar generatorul, iar pentru fiecare set nou de numere aleatoare obțin o față nouă.

## Slide 7: 21,551 anime faces, no labels
*CODE §1 · DATASET*

> În notebook: `anime_face_results.ipynb` → **1 Dataset**

- Prima secțiune din notebook sunt datele, adică Anime Face Dataset de pe Kaggle.
- Sunt 21.551 de fețe de 64 pe 64 de pixeli, și nu am nevoie de etichete, pentru că un GAN învață doar din imagini.
- Am observat că arhiva conține fiecare imagine de două ori, în două foldere, așa că la evaluare am scos duplicatele, ca scorurile să fie corecte.

## Slide 8: Four runs, one change at a time
*CODE §2 · EXPERIMENTS*

> În notebook: `anime_face_results.ipynb` → **2 Experiment configuration**

- În a doua secțiune pregătesc experimentele. Am antrenat patru modele și de fiecare dată am schimbat un singur lucru, ca să știu exact de unde vine diferența.
- dcgan e modelul de bază din tutorialul de la curs, un model simplu în care imaginea crește pas cu pas.
- stylegan e modelul meu principal, iar stylegan_small e același model la jumătate din mărime, ca să verific dacă îmbunătățirea vine din design sau doar din faptul că modelul e mai mare.
- stylegan_perc are în plus un perceptual loss, care compară și caracteristicile imaginilor extrase de o rețea VGG16.

## Slide 9: StyleGAN: style at every size
*CODE §3 · MAIN MODEL*

> În notebook: `anime_face_results.ipynb` → **3 Training**

- În secțiunea a treia se antrenează modelele, iar acesta e modelul meu principal, inspirat din StyleGAN de la NVIDIA.
- Numerele aleatoare trec mai întâi printr-o rețea de mapare, care le transformă într-un stil, pe care îl numim w.
- Imaginea nu pornește direct din numerele aleatoare, ci dintr-un bloc de 4 pe 4 pe care modelul îl învață singur.
- Stilul se aplică la fiecare mărime, de la 4 până la 64 de pixeli, printr-o operație numită AdaIN. Straturile de la început controlează forma, iar cele de la final controlează culorile.
- Zgomotul adăugat la fiecare strat se ocupă de detaliile mici, cum ar fi firele de păr.
- În total, generatorul are 5,6 milioane de parametri.
- Tot în secțiunea 3 se antrenează și discriminatorul. El face drumul invers: micșorează imaginea pas cu pas, de la 64 la 4 pixeli, și la final dă un singur număr, adică cât de reală pare imaginea.
- Are în plus un strat care verifică dacă imaginile seamănă prea mult între ele, ca generatorul să nu producă mereu aceeași față, și o penalizare numită R1, care ține antrenarea stabilă.

## Slide 10: From noise to faces
*CODE §3.3 · TRAINING*

> În notebook: `anime_face_results.ipynb` → **3.3 Samples from fixed latent vectors during training**

- Secțiunea 3.3 arată cum învață modelul. Sunt aceleași numere aleatoare după epocile 1, 8, 16 și 30.
- După prima epocă e doar zgomot colorat, la epoca 8 încep să se vadă fețe, iar la epoca 30 ochii și părul sunt deja clare.
- Curbele de loss din notebook arată că cele două rețele rămân în echilibru pe tot parcursul antrenării.

## Slide 11: StyleGAN wins clearly
*CODE §4 · RESULTS*

> În notebook: `anime_face_results.ipynb` → **4 Quantitative evaluation**

- În secțiunea a patra măsor calitatea. Scorul principal e FID, care compară 10.000 de imagini reale cu 10.000 de imagini generate, și cu cât e mai mic, cu atât mai bine.
- Modelul de bază are 50,3, iar StyleGAN-ul meu ajunge la 37,4.
- Chiar și varianta la jumătate din mărime bate modelul de bază, deși are mai puțini parametri, deci contează designul, nu doar mărimea.
- Cu perceptual loss scorul scade la 28, adică e cu 44 la sută mai bun decât modelul de bază.

## Slide 12: Same random numbers, four models
*CODE §4.1 · RESULTS*

> În notebook: `anime_face_results.ipynb` → **4.1 Samples from the final models**

- În secțiunea 4.1 diferența se vede și cu ochiul liber, pentru că am folosit aceleași numere aleatoare pentru toate cele patru modele.
- Modelul de bază, din stânga, are mai multe fețe stricate, iar modelele StyleGAN au ochi și păr mai curate.

## Slide 13: Truncation: closer to the average face
*CODE §5 · EXTENSION*

> În notebook: `anime_face_results.ipynb` → **5 Extension: truncation trick**

- Secțiunea a cincea e prima mea extensie, truncation trick.
- Toate stilurile au o medie, iar valoarea psi spune cât de tare e trasă fiecare față spre fața medie.
- În grilă, fiecare rând e o față, iar psi crește de la stânga la dreapta. Cu psi mic fețele sunt curate, dar seamănă între ele, iar cu psi mare sunt mai unice, dar apar mai multe greșeli.
- Când am măsurat, realismul a crescut de la 0,48 la 0,89, dar varietatea a scăzut aproape la zero, așa că folosesc psi 0,7 ca echilibru.

## Slide 14: Style mixing: each layer has a job
*CODE §6 · EXTENSION*

> În notebook: `anime_face_results.ipynb` → **6 Latent space: interpolation and style mixing**

- În secțiunea a șasea fac style mixing, adică iau stilurile a două fețe și le amestec strat cu strat.
- Dacă iau straturile grosiere de la cealaltă față, se schimbă poziția capului și forma feței.
- Dacă iau straturile din mijloc, se schimbă detaliile ochilor și ale părului.
- Iar dacă iau doar straturile fine, se schimbă numai culorile.
- Asta arată că fiecare strat are rolul lui.

## Slide 15: What I learned
*TAKEAWAYS*

- Ca să închei, designul StyleGAN a scăzut FID-ul de la 50 la 37, iar perceptual loss l-a dus până la 28, și stilurile se pot controla.
- Ca limite, imaginile au doar 64 pe 64 de pixeli, varietatea fețelor e destul de mică, iar ponderile finale de pe Kaggle s-au pierdut.

## Slide 16: What I built
*MY CONTRIBUTION*

- Am pornit de la exemplele domnului Bădică de la curs: modelul DCGAN și Anime Face Dataset. Restul l-am construit eu.
- Contribuția mea principală a fost o soluție pentru când rămân fără GPU: checkpoint-uri salvate după fiecare epocă, cu care pot continua pe altă platformă de unde am rămas. Sincer, nici Colab, nici Kaggle nu m-au ajutat foarte mult, pentru că dataset-ul meu e format din imagini și cere mult GPU.
- Cealaltă parte a contribuției mele este Chibi Studio.

## Slide 17: References
*SOURCES*

- Ca referințe, m-am bazat în mare parte pe exemplele domnului Bădică de la curs.

## Slide 18: Questions?
*THANK YOU*

- Vă mulțumesc! Dacă aveți întrebări, vă răspund cu plăcere.
