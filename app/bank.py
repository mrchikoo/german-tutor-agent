"""Hand-written exercise bank used in mock mode and as the LLM fallback.

Every item was written (and checked) by hand; it is deliberately small. In LLM
mode the model generates fresh items on top of this.
Fields: skill, type, difficulty 1-5, text, answer, accepted, hint, de, en.
"""
from .schemas import Exercise
from .taxonomy import SKILL_DEFAULT_ERROR

INSTR = {
    "gap_fill": ("Ergänzen Sie die Lücke.", "Fill in the gap."),
    "vocab": ("Wählen Sie das passende Wort.", "Choose the word that fits the context."),
    "transform": ("Formen Sie den Satz um.", "Rewrite the sentence as instructed."),
}


def _g(skill, d, text, ans, de, en, hint="", acc=(), typ="gap_fill", opts=(), instr=None, err=None):
    i_de, i_en = INSTR[typ]
    if instr:
        i_en = instr
    return dict(
        skill=skill, type=typ, difficulty=d, instruction_de=i_de, instruction_en=i_en,
        text=text, answer=ans, accepted=list(acc), options=list(opts), hint_en=hint,
        explanation_de=de, explanation_en=en,
        error_type=err or SKILL_DEFAULT_ERROR[skill],
    )


def _t(skill, d, text, ans, de, en, instr, hint="", acc=(), err=None):
    return _g(skill, d, text, ans, de, en, hint, acc, "transform", (), instr, err)


K, P, N, A, R, W = "konjunktiv2", "passiv", "nebensaetze", "adjektivendungen", "praepositionen", "wortschatz"

RAW = [
    # ---- Konjunktiv II -------------------------------------------------
    _g(K, 1, "Wenn ich du ___, würde ich ihn anrufen.", "wäre",
       "Irreale Bedingung: „sein“ wird zu „wäre“.", "Unreal condition: 'sein' becomes 'wäre'.", "Konjunktiv II of sein"),
    _g(K, 1, "Wenn ich mehr Zeit ___, würde ich öfter ins Kino gehen.", "hätte",
       "„haben“ im Konjunktiv II heißt „hätte“.", "'haben' in Konjunktiv II is 'hätte'.", "Konjunktiv II of haben"),
    _t(K, 1, "Können Sie mir helfen?", "Könnten Sie mir helfen?",
       "Mit Konjunktiv II klingt die Bitte höflicher.", "Konjunktiv II makes the request more polite.",
       "Make it more polite with Konjunktiv II.", acc=["Würden Sie mir helfen?"]),
    _g(K, 2, "An deiner Stelle ___ ich das Angebot annehmen.", "würde",
       "Rat: „würde“ + Infinitiv am Satzende.", "Advice: 'würde' + infinitive at the end.", "würde + infinitive", acc=["würde"]),
    _g(K, 2, "Ich ___ gern eine Weltreise machen.", "würde",
       "Wunsch: „würde“ + Infinitiv.", "Wish: 'würde' + infinitive.", "", acc=["möchte"]),
    _t(K, 2, "Ich habe kein Auto, deshalb fahre ich nicht ans Meer.", "Wenn ich ein Auto hätte, würde ich ans Meer fahren.",
       "Irreale Bedingung: Nebensatz mit „hätte“, Hauptsatz mit „würde“ + Infinitiv.",
       "Unreal condition: subordinate clause with 'hätte', main clause with 'würde' + infinitive.",
       "Rewrite as an unreal wish: 'Wenn ich … hätte, …'", acc=["Wenn ich ein Auto hätte, führe ich ans Meer.", "Hätte ich ein Auto, würde ich ans Meer fahren."]),
    _g(K, 3, "Wäre das Wetter besser gewesen, ___ wir den Ausflug gemacht.", "hätten",
       "Vergangenheit: Konjunktiv II von „haben“ + Partizip II.", "Past unreal: Konjunktiv II of 'haben' + participle.", "wir + hätte-form"),
    _g(K, 3, "Er tut so, ___ ___ er alles wüsste.", "als ob",
       "„als ob“ + Konjunktiv II drückt einen unwirklichen Vergleich aus.", "'als ob' + Konjunktiv II expresses an unreal comparison.", "two words", acc=["als ob"]),
    _t(K, 3, "Ich habe nicht gelernt und deshalb die Prüfung nicht bestanden.", "Wenn ich gelernt hätte, hätte ich die Prüfung bestanden.",
       "Vergangenheit: „hätte“ + Partizip II in beiden Teilen.",
       "Past unreal: 'hätte' + participle in both clauses.", "Rewrite as a past unreal condition.",
       acc=["Hätte ich gelernt, hätte ich die Prüfung bestanden."]),
    _t(K, 3, "Leider habe ich keine Zeit. Ich würde gern mitkommen.", "Wenn ich Zeit hätte, würde ich mitkommen.",
       "Wunsch und Realität: „Wenn ich Zeit hätte, …“.", "Wish vs. reality: 'Wenn ich Zeit hätte, …'.", "Combine into one unreal sentence.",
       acc=["Hätte ich Zeit, würde ich mitkommen.", "Wenn ich Zeit hätte, würde ich gern mitkommen."]),
    _g(K, 4, "Wenn er pünktlicher ___ ___, hätte er den Zug nicht verpasst.", "gewesen wäre",
       "Vergangenheit: Partizip II + „wäre“ (Perfekt mit sein).", "Past: participle + 'wäre' (sein-perfect).", "past of sein, two words", acc=["gewesen wäre"]),

    # ---- Passiv --------------------------------------------------------
    _g(P, 1, "Das Fenster ___ jeden Tag geöffnet.", "wird",
       "Vorgangspassiv Präsens: werden + Partizip II.", "Present passive: werden + participle.", "werden"),
    _g(P, 1, "Die Hausaufgaben ___ gestern kontrolliert.", "wurden",
       "Präteritum Plural: „wurden“ + Partizip II.", "Past plural: 'wurden' + participle."),
    _t(P, 2, "Der Mechaniker repariert das Auto.", "Das Auto wird vom Mechaniker repariert.",
       "Das Objekt wird Subjekt; der Handelnde steht mit „von“ + Dativ.", "The object becomes the subject; the agent takes 'von' + dative.",
       "Rewrite in the passive.", acc=["Das Auto wird von dem Mechaniker repariert."]),
    _t(P, 2, "Man baute die Brücke 1950.", "Die Brücke wurde 1950 gebaut.",
       "„man“ fällt weg; „wurde“ + Partizip II.", "'man' disappears; 'wurde' + participle.", "Rewrite in the passive (Präteritum).",
       acc=["1950 wurde die Brücke gebaut."]),
    _g(P, 3, "Das Paket ist schon gestern geschickt ___.", "worden",
       "Perfekt Passiv: „ist … Partizip II + worden“.", "Passive perfect: 'ist … participle + worden'.", "not 'geworden'"),
    _g(P, 3, "Die Formulare müssen bis Freitag ausgefüllt ___.", "werden",
       "Modalverb + Partizip II + „werden“.", "Modal verb + participle + 'werden'."),
    _t(P, 3, "Man hat den Täter gestern verhaftet.", "Der Täter ist gestern verhaftet worden.",
       "Perfekt Passiv: „ist … verhaftet worden“.", "Passive perfect: 'ist … verhaftet worden'.", "Rewrite in the passive perfect.",
       acc=["Gestern ist der Täter verhaftet worden.", "Der Täter wurde gestern verhaftet."]),
    _t(P, 4, "Man muss die Rechnung bis Montag bezahlen.", "Die Rechnung muss bis Montag bezahlt werden.",
       "Modalverb im Passiv: Partizip II + „werden“ am Ende.", "Modal passive: participle + 'werden' at the end.", "Rewrite in the passive.",
       acc=["Bis Montag muss die Rechnung bezahlt werden."]),
    _g(P, 4, "Das Geschäft ___ von 12 bis 14 Uhr geschlossen.", "ist",
       "Zustandspassiv beschreibt einen Zustand: sein + Partizip II.", "Stative passive describes a state: sein + participle.", "state, not process"),
    _t(P, 5, "Man darf hier nicht rauchen.", "Hier darf nicht geraucht werden.",
       "Unpersönliches Passiv ohne Subjekt.", "Impersonal passive without a subject.", "Rewrite as an impersonal passive.",
       acc=["Es darf hier nicht geraucht werden."]),
    _t(P, 5, "Das Problem lässt sich leicht lösen.", "Das Problem kann leicht gelöst werden.",
       "„sich lassen“ + Infinitiv ≈ Passiv mit „können“.", "'sich lassen' + infinitive ≈ passive with 'können'.", "Rewrite with a modal passive."),

    # ---- Nebensätze ----------------------------------------------------
    _g(N, 1, "Ich bleibe zu Hause, ___ ich krank bin.", "weil",
       "„weil“ leitet einen Grund-Nebensatz ein, das Verb steht am Ende.", "'weil' introduces a reason clause; verb goes last.", "", acc=["da"]),
    _g(N, 1, "Ich weiß nicht, ___ er heute kommt.", "ob",
       "Ja/Nein-Frage im Nebensatz: „ob“.", "Yes/no question in a subordinate clause: 'ob'."),
    _g(N, 2, "___ es regnet, gehen wir spazieren.", "Obwohl",
       "„obwohl“ drückt einen Gegensatz aus.", "'obwohl' expresses a concession.", "", acc=["Obwohl"]),
    _g(N, 2, "Der Mann, ___ neben mir wohnt, ist Arzt.", "der",
       "Relativpronomen: maskulin, Nominativ.", "Relative pronoun: masculine, nominative.", "who?"),
    _g(N, 2, "Das Buch, ___ ich gestern gekauft habe, ist spannend.", "das",
       "Relativpronomen: neutrum, Akkusativ.", "Relative pronoun: neuter, accusative."),
    _t(N, 2, "Ich gehe nicht aus. Ich bin müde. (weil)", "Ich gehe nicht aus, weil ich müde bin.",
       "Nach „weil“ steht das Verb am Ende.", "After 'weil' the verb goes to the end.", "Combine with 'weil'.",
       acc=["Weil ich müde bin, gehe ich nicht aus."], err="nebensatz_wortstellung"),
    _t(N, 3, "Er lernt viel. Er will die Prüfung bestehen. (um … zu)", "Er lernt viel, um die Prüfung zu bestehen.",
       "„um … zu“ + Infinitiv, wenn das Subjekt gleich ist.", "'um … zu' + infinitive when the subject is the same.", "Combine with 'um … zu'.",
       acc=["Er lernt viel, damit er die Prüfung besteht.", "Um die Prüfung zu bestehen, lernt er viel."], err="konnektor"),
    _t(N, 3, "Ich rufe dich an. Vorher fahre ich los. (bevor, Nebensatz zuerst)", "Bevor ich losfahre, rufe ich dich an.",
       "Nebensatz zuerst → danach Verb an Position 1 im Hauptsatz.", "Subordinate clause first → verb comes first in the main clause.",
       "Start with the 'bevor' clause.", err="wortstellung"),
    _g(N, 3, "Er ist krank, ___ kann er nicht kommen.", "deshalb",
       "„deshalb“ ist ein Adverb: danach Verb auf Position 2.", "'deshalb' is an adverb: the verb follows in position 2.", "so / therefore",
       acc=["deswegen", "darum", "daher", "also"], err="konnektor"),
    _t(N, 3, "Sie hat keine Zeit. Sie hilft trotzdem. (obwohl, Nebensatz zuerst)", "Obwohl sie keine Zeit hat, hilft sie.",
       "Obwohl-Satz zuerst, Verb am Ende; dann Verb + Subjekt.", "Obwohl-clause first, verb last; then verb + subject.", "Start with 'obwohl'.",
       acc=["Obwohl sie keine Zeit hat, hilft sie trotzdem."], err="nebensatz_wortstellung"),
    _t(N, 4, "Ich habe gegessen. Dann habe ich abgespült. (nachdem)", "Nachdem ich gegessen hatte, habe ich abgespült.",
       "Vorzeitigkeit: Plusquamperfekt im Nebensatz mit „nachdem“.", "Prior action: past perfect in the 'nachdem' clause.", "Start with 'Nachdem'.",
       acc=["Nachdem ich gegessen hatte, spülte ich ab."], err="konnektor"),
    _g(N, 4, "Je mehr ich übe, ___ besser wird mein Deutsch.", "desto",
       "„je … desto/umso“ + Komparativ.", "'je … desto/umso' + comparative.", "", acc=["umso"], err="konnektor"),
    _g(N, 4, "Ich frage mich, ___ ich den Job annehmen soll.", "ob",
       "Indirekte Frage ohne Fragewort: „ob“.", "Indirect question with no question word: 'ob'."),

    # ---- Adjektivendungen ---------------------------------------------
    _g(A, 1, "Das ist ein groß___ Haus.", "es", "Nominativ neutrum nach „ein“: -es.", "Nominative neuter after 'ein': -es.", "ending only"),
    _g(A, 2, "Ich brauche eine warm___ Jacke.", "e", "Akkusativ feminin nach „eine“: -e.", "Accusative feminine after 'eine': -e.", "ending only"),
    _g(A, 2, "Ich kaufe einen neu___ Computer.", "en", "Akkusativ maskulin nach „einen“: -en.", "Accusative masculine after 'einen': -en.", "ending only"),
    _g(A, 2, "Die klein___ Kinder spielen im Garten.", "en", "Plural nach bestimmtem Artikel: -en.", "Plural after a definite article: -en.", "ending only"),
    _g(A, 3, "Wir wohnen in einer ruhig___ Gegend.", "en", "Dativ feminin: -en.", "Dative feminine: -en.", "ending only"),
    _g(A, 3, "Ich liebe frisch___ Brot.", "es", "Ohne Artikel, Akkusativ neutrum: -es.", "No article, accusative neuter: -es.", "ending only"),
    _g(A, 4, "Das ist das Auto meines neu___ Nachbarn.", "en", "Genitiv maskulin: -en.", "Genitive masculine: -en.", "ending only"),
    _g(A, 4, "Trotz des schlecht___ Wetters sind wir gewandert.", "en", "Genitiv neutrum nach „des“: -en.", "Genitive neuter after 'des': -en.", "ending only"),

    # ---- Präpositionen -------------------------------------------------
    _g(R, 1, "Ich warte ___ den Bus.", "auf", "„warten auf“ + Akkusativ.", "'warten auf' + accusative."),
    _g(R, 1, "Er interessiert sich ___ Musik.", "für", "„sich interessieren für“ + Akkusativ.", "'sich interessieren für' + accusative."),
    _g(R, 2, "Sie denkt oft ___ ihre Familie.", "an", "„denken an“ + Akkusativ.", "'denken an' + accusative."),
    _g(R, 2, "Ich freue mich ___ das Wochenende.", "auf", "Zukunft: „sich freuen auf“; Vergangenheit: „über“.", "Future: 'sich freuen auf'; present/past: 'über'.", "future event"),
    _g(R, 3, "Er hat sich ___ den neuen Kollegen geärgert.", "über", "„sich ärgern über“ + Akkusativ.", "'sich ärgern über' + accusative."),
    _g(R, 3, "Ich bin ___ deinem Vorschlag einverstanden.", "mit", "„einverstanden sein mit“ + Dativ.", "'einverstanden sein mit' + dative."),
    _g(R, 4, "Sie hat sich ___ den Job beworben.", "um", "„sich bewerben um“ + Akkusativ.", "'sich bewerben um' + accusative."),
    _g(R, 4, "Das hängt ___ dem Wetter ab.", "von", "„abhängen von“ + Dativ.", "'abhängen von' + dative."),
    _g(R, 4, "Wegen ___ Staus kam er zu spät.", "des", "„wegen“ + Genitiv (schriftlich korrekt).", "'wegen' + genitive (correct in writing).", "genitive article", err="kasus"),

    # ---- Wortschatz im Kontext ----------------------------------------
    _g(W, 1, "Ich habe leider meinen Schlüssel ___. (verloren / verlernt / verlassen)", "verloren",
       "„verlieren“ = nicht mehr haben.", "'verlieren' = to lose.", typ="vocab", opts=["verloren", "verlernt", "verlassen"]),
    _g(W, 2, "Nach dem Studium möchte ich mich bei verschiedenen Firmen ___. (bewerben / bekommen / benutzen)", "bewerben",
       "„sich bewerben bei“ = to apply to.", "'sich bewerben bei' = to apply to.", typ="vocab", opts=["bewerben", "bekommen", "benutzen"]),
    _g(W, 2, "Die Mieten sind stark ___, deshalb ist Wohnen teurer geworden. (gestiegen / gefallen / gebaut)", "gestiegen",
       "Preise „steigen“ – Partizip: gestiegen.", "Prices 'steigen' (rise) – participle: gestiegen.", typ="vocab", opts=["gestiegen", "gefallen", "gebaut"]),
    _g(W, 3, "Er hat sich bei mir für die Verspätung ___. (entschuldigt / verziehen / bedankt)", "entschuldigt",
       "„sich entschuldigen für“ = to apologise for.", "'sich entschuldigen für' = to apologise for.", typ="vocab", opts=["entschuldigt", "verziehen", "bedankt"]),
    _g(W, 3, "Das Unternehmen plant, nächstes Jahr ein neues Büro zu ___. (eröffnen / öffnen / anfangen)", "eröffnen",
       "Ein Geschäft/Büro „eröffnet“ man; eine Tür „öffnet“ man.", "You 'eröffnen' a shop/office; you 'öffnen' a door.", typ="vocab", opts=["eröffnen", "öffnen", "anfangen"]),
    _g(W, 3, "Es ist wichtig, dass man sich rechtzeitig um ein Visum ___. (kümmert / sorgt / pflegt)", "kümmert",
       "„sich um etwas kümmern“.", "'sich um etwas kümmern' = to take care of something.", typ="vocab", opts=["kümmert", "sorgt", "pflegt"]),
    _g(W, 4, "Der Zeuge hat die Aussage des Angeklagten ___. (bestätigt / bestellt / bestimmt)", "bestätigt",
       "„bestätigen“ = confirm.", "'bestätigen' = to confirm.", typ="vocab", opts=["bestätigt", "bestellt", "bestimmt"]),
    _g(W, 4, "Die Zahl der Arbeitslosen ist im Vergleich zum Vorjahr leicht ___. (zurückgegangen / zurückgekommen / zurückgeblieben)", "zurückgegangen",
       "Zahlen „gehen zurück“ = sinken.", "Numbers 'gehen zurück' = decrease.", typ="vocab", opts=["zurückgegangen", "zurückgekommen", "zurückgeblieben"]),
    _g(W, 5, "Wir sind auf die Unterstützung unserer Kollegen ___. (angewiesen / angefangen / angekommen)", "angewiesen",
       "„auf etwas angewiesen sein“ = depend on.", "'auf etwas angewiesen sein' = to depend on.", typ="vocab", opts=["angewiesen", "angefangen", "angekommen"]),
]


def _w(d, prompt, min_words, feats, hint):
    return dict(
        skill="schreiben", type="writing", difficulty=d,
        instruction_de="Schreiben Sie einen kurzen Text.", instruction_en=f"Write a short text (at least {min_words} words).",
        text=prompt, answer="", accepted=[], options=[], hint_en=hint,
        explanation_de="", explanation_en="", error_type="sonstiges",
        min_words=min_words, required_features=feats,
    )


RAW += [
    _w(2, "Ihre Heizung funktioniert seit drei Tagen nicht. Schreiben Sie eine E-Mail an Ihren Vermieter: Beschreiben Sie das Problem und bitten Sie um eine schnelle Lösung.",
       50, [], "Formal greeting, problem, request, polite closing."),
    _w(3, "Forumsbeitrag: Homeoffice – Vorteile und Nachteile. Nennen Sie je ein Argument und verwenden Sie mindestens einen Konnektor (z. B. obwohl, deshalb, einerseits … andererseits).",
       70, ["konnektoren"], "Use at least one connector."),
    _w(3, "Sollten Autos aus den Stadtzentren verbannt werden? Nennen Sie zwei Argumente und ein Gegenargument.",
       70, ["konnektoren"], "Pro, pro, counter-argument."),
    _w(4, "Was würden Sie tun, wenn Sie ein Jahr lang nicht arbeiten müssten? Verwenden Sie mindestens drei Sätze mit Konjunktiv II.",
       60, ["konjunktiv2"], "wenn ich … hätte/wäre, würde ich …"),
    _w(4, "Sie haben online ein Produkt bestellt, das beschädigt ankam. Schreiben Sie an den Kundenservice und formulieren Sie höflich, was Sie erwarten.",
       70, ["konjunktiv2"], "Polite requests: Ich würde mich freuen, wenn …"),
    _w(5, "Sollte man Fremdsprachen schon im Kindergarten lernen? Schreiben Sie einen Kommentar und verwenden Sie Passivkonstruktionen und Nebensätze.",
       90, ["konnektoren", "passiv"], "Include passive: Sprachen sollten … gelernt werden."),
]

BANK = [Exercise(**r) for r in RAW]

PRONUNCIATION_SENTENCES = [
    "Ich möchte mich für die Stelle als Werkstudent bewerben.",
    "Könnten Sie mir bitte erklären, wie das Formular ausgefüllt werden muss?",
    "Die Ergebnisse der Umfrage wurden gestern veröffentlicht.",
    "Obwohl es stark regnete, sind wir zum Bahnhof gelaufen.",
    "Wenn ich mehr Zeit hätte, würde ich öfter ins Theater gehen.",
    "Zwischen Frühling und Sommer ändert sich das Wetter schnell.",
    "Sie hat sich über das schöne Geschenk sehr gefreut.",
    "Wir müssen das Problem so schnell wie möglich lösen.",
    "Welche Möglichkeiten gibt es für die Weiterbildung in Ihrem Unternehmen?",
    "Der Zug nach München fährt von Gleis zwölf ab.",
]
