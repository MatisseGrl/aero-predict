"""
Figures Plotly de l'application de demo (aucune dependance a Streamlit : testables seules).

Regles de lisibilite, pensees pour un videoprojecteur et un jury :
- une couleur FIXE par modele, la meme sur toutes les pages (COULEURS_MODELES) ;
- le ROUGE est reserve au danger : zone d'alerte, seuil, alertes ;
- chaque figure a un titre explicite, des axes avec unites et une legende ;
- les nombres des info-bulles sont ecrits a la francaise (virgule decimale, espace des milliers).
"""

import math

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.contrat_predictions import MODELES_CONNUS

# ---------------------------------------------------------------------------------------------------
# Couleurs (palette lisible par les daltoniens, inspiree d'Okabe et Ito)
# ---------------------------------------------------------------------------------------------------

# une couleur par modele, identique sur toutes les pages
COULEURS_MODELES = {
    "reference_naive": "#A6761D",  # brun
    "random_forest": "#0072B2",  # bleu fonce
    "xgboost_phase3": "#56B4E9",  # bleu ciel
    "lightgbm": "#E69F00",  # orange
    "lstm": "#8E44AD",  # violet : LSTM (5 reseaux)
    "lstm_1_reseau": "#CC79A7",  # violet rose (Okabe et Ito) : LSTM (1 reseau), meme famille que le LSTM
    "cnn1d": "#16A085",  # bleu-vert
}
COULEUR_GRAINE_AUTRE = "#9E9E9E"  # gris : graines du LSTM qui ne sont pas un modele de la demo (encadre 1 ou 5 LSTM)
COULEUR_MODELE_INCONNU = "#555555"  # gris fonce, si un nouveau modele apparait un jour

COULEUR_VERITE = "#111111"  # RUL vraie : noir
COULEUR_VERITE_PLAFONNEE = "#7F7F7F"  # RUL vraie plafonnee a 125 : gris, en pointilles
COULEUR_DANGER = "#D62728"  # rouge : reserve au danger et aux alertes

# preuve "le modele ne triche pas" (page "Tester un moteur") : bleu nuit = ce que le modele a recu, gris = les
# vrais vols futurs, ambre fonce = les vols futurs sabotes (ambre et non rouge : rouge reste reserve au danger)
COULEUR_MESURES_RECUES = "#1F4E79"  # bleu nuit
COULEUR_FUTUR_VRAI = "#9E9E9E"  # gris
COULEUR_SABOTAGE = "#B35806"  # ambre fonce : courbe sabotee
COULEUR_ZONE_SABOTEE = "#F1A340"  # ambre clair : fond de la zone des vols futurs sabotes

TAILLE_POLICE = 16  # police de base des figures (lisible au fond d'une salle)

# configuration de la barre d'outils Plotly passee a st.plotly_chart (zoom et survol gardes)
CONFIG_PLOTLY = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def couleur_modele(modele):
    """
    Renvoie la couleur fixe d'un modele.

    Parameters
    ----------
    modele : str
        La cle du modele (ex. "lstm").

    Returns
    -------
    str
        Une couleur hexadecimale.
    """
    return COULEURS_MODELES.get(modele, COULEUR_MODELE_INCONNU)


def appliquer_style(fig, titre, titre_x, titre_y, hauteur=480):
    """
    Applique le style commun a toutes les figures : fond blanc, police lisible, legende sous le graphique.

    Parameters
    ----------
    fig : plotly.graph_objects.Figure
        La figure a modifier (modifiee sur place).
    titre : str
        Le titre affiche en haut.
    titre_x, titre_y : str
        Les titres des axes (avec les unites).
    hauteur : int, optionnel
        La hauteur en pixels (480 par defaut).

    Returns
    -------
    plotly.graph_objects.Figure
        La meme figure (pour enchainer les appels).
    """
    fig.update_layout(
        template="plotly_white",
        title={"text": titre, "x": 0.0, "xanchor": "left", "font": {"size": TAILLE_POLICE + 3}},
        font={"size": TAILLE_POLICE},
        height=hauteur,
        margin={"l": 70, "r": 30, "t": 70, "b": 60},
        legend={"orientation": "h", "yanchor": "top", "y": -0.18, "xanchor": "left", "x": 0.0},
        separators=", ",  # virgule decimale et espace des milliers, a la francaise
        hoverlabel={"font": {"size": TAILLE_POLICE - 1}},
    )
    fig.update_xaxes(title_text=titre_x, showgrid=True, gridcolor="#E5E5E5", zeroline=False)
    fig.update_yaxes(title_text=titre_y, showgrid=True, gridcolor="#E5E5E5", zeroline=False)
    return fig


def ajouter_zone_alerte(fig, seuil_alerte):
    """
    Colore en rouge pale la zone RUL <= seuil et trace la ligne du seuil (tirets rouges).

    Parameters
    ----------
    fig : plotly.graph_objects.Figure
        La figure (modifiee sur place).
    seuil_alerte : float
        Le seuil d'alerte en cycles.

    Returns
    -------
    None
    """
    fig.add_hrect(y0=0, y1=seuil_alerte, fillcolor=COULEUR_DANGER, opacity=0.08, line_width=0)
    fig.add_hline(
        y=seuil_alerte, line_dash="dash", line_color=COULEUR_DANGER, line_width=1.5,
        annotation_text=f"seuil d'alerte : {seuil_alerte:g} cycles", annotation_position="top left",
        annotation_font={"color": COULEUR_DANGER, "size": TAILLE_POLICE - 2},
    )


# ---------------------------------------------------------------------------------------------------
# Page "Tester un moteur"
# ---------------------------------------------------------------------------------------------------

def figure_prediction_en_direct(predictions, seuil_alerte, titre, cycle_max_axe, rul_max_axe, verite=None, bande=None):
    """
    Trace la RUL predite EN DIRECT par chaque modele, du cycle 1 au cycle courant, et la verite si revelee.

    Les axes sont fixes (toute la duree du moteur) : pendant la lecture, les courbes avancent dans un cadre
    qui ne bouge pas. Tant que `verite` vaut None, AUCUNE information sur la RUL vraie n'est dans la figure
    (ni courbe, ni info-bulle) : rien ne peut fuiter vers le navigateur.

    Parameters
    ----------
    predictions : dict
        cle du modele -> liste des RUL predites aux cycles 1, 2, ..., t (meme longueur pour tous).
    seuil_alerte : float
        Le seuil d'alerte en cycles.
    titre : str
        Le titre de la figure.
    cycle_max_axe : int
        Le dernier cycle du moteur (fixe l'axe horizontal).
    rul_max_axe : float
        La plus grande RUL a afficher (fixe l'axe vertical).
    verite : pandas.DataFrame ou None, optionnel
        Lignes des cycles 1..t : "time_cycles", "rul_vraie", "rul_vraie_cappee" ; None : verite cachee.
    bande : tuple (str, list de float, list de float) ou None, optionnel
        L'intervalle du modele principal : (cle du modele, bornes basses, bornes hautes) aux cycles 1..t, trace
        comme une bande translucide de la couleur du modele, sous les courbes. None : pas de bande.

    Returns
    -------
    plotly.graph_objects.Figure
        La figure.
    """
    fig = go.Figure()
    ajouter_zone_alerte(fig, seuil_alerte)

    # bande de l'intervalle (deux traces : la borne haute invisible, puis la borne basse remplie jusqu'a elle)
    if bande is not None and len(bande[1]) > 0:
        modele_bande, bornes_basses, bornes_hautes = bande
        cycles_bande = list(range(1, len(bornes_basses) + 1))
        nom_bande = MODELES_CONNUS.get(modele_bande, modele_bande)
        fig.add_trace(go.Scatter(
            x=cycles_bande, y=bornes_hautes, mode="lines", line={"width": 0}, showlegend=False,
            legendgroup=modele_bande, hovertemplate=f"Borne haute {nom_bande} : " + "%{y:.0f} cycles<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=cycles_bande, y=bornes_basses, mode="lines", line={"width": 0}, fill="tonexty",
            fillcolor=couleur_modele(modele_bande), opacity=0.2, name=f"Intervalle {nom_bande}",
            legendgroup=modele_bande, hovertemplate=f"Borne basse {nom_bande} : " + "%{y:.0f} cycles<extra></extra>",
        ))

    # verite (seulement si elle a ete revelee)
    if verite is not None and len(verite) > 0:
        fig.add_trace(go.Scatter(
            x=verite["time_cycles"], y=verite["rul_vraie"], mode="lines", name="RUL vraie",
            line={"color": COULEUR_VERITE, "width": 3}, hovertemplate="RUL vraie : %{y:.0f} cycles<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=verite["time_cycles"], y=verite["rul_vraie_cappee"], mode="lines",
            name="RUL vraie plafonnée à 125 (cible apprise)",
            line={"color": COULEUR_VERITE_PLAFONNEE, "width": 2.5, "dash": "dot"},
            hovertemplate="RUL vraie plafonnée : %{y:.0f} cycles<extra></extra>",
        ))

    # une courbe par modele (cycles 1..t), un point sur le cycle courant, un triangle a la premiere alerte
    cycle_courant = 0
    for modele in predictions:
        valeurs = predictions[modele]
        if len(valeurs) == 0:
            continue
        cycles = list(range(1, len(valeurs) + 1))
        cycle_courant = max(cycle_courant, len(valeurs))
        couleur = couleur_modele(modele)
        nom = MODELES_CONNUS.get(modele, modele)
        fig.add_trace(go.Scatter(
            x=cycles, y=valeurs, mode="lines", name=nom, line={"color": couleur, "width": 3}, legendgroup=modele,
            hovertemplate=f"{nom} : " + "%{y:.1f} cycles<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=[cycles[-1]], y=[valeurs[-1]], mode="markers", showlegend=False, legendgroup=modele, hoverinfo="skip",
            marker={"color": couleur, "size": 13, "line": {"color": "white", "width": 2}},
        ))
        for position in range(len(valeurs)):  # premiere alerte : RUL predite <= seuil (regle de src/alertes.py)
            if valeurs[position] <= seuil_alerte:
                fig.add_trace(go.Scatter(
                    x=[cycles[position]], y=[valeurs[position]], mode="markers", showlegend=False,
                    legendgroup=modele, hovertemplate=f"1re alerte {nom} : cycle {cycles[position]}<extra></extra>",
                    marker={"color": couleur, "size": 17, "symbol": "triangle-down",
                            "line": {"color": COULEUR_DANGER, "width": 2}},
                ))
                break

    # trait vertical du cycle courant
    if cycle_courant > 0:
        fig.add_vline(x=cycle_courant, line_dash="dot", line_color="#555555", line_width=1.5)

    appliquer_style(fig, titre, "Cycle (vol) reçu", "RUL (cycles restants)", hauteur=460)
    fig.update_xaxes(range=[0, cycle_max_axe + max(3, 0.02 * cycle_max_axe)])
    fig.update_yaxes(range=[0, rul_max_axe * 1.08])
    fig.update_layout(hovermode="x unified")
    return fig


def puissances_de_dix(minimum, maximum):
    """
    Graduations d'un axe logarithmique : les puissances de 10 qui encadrent [minimum, maximum].

    Exemple : minimum 47, maximum 48 500 -> [10, 100, 1 000, 10 000, 100 000].

    Parameters
    ----------
    minimum, maximum : float
        Les valeurs extremes a afficher (strictement positives).

    Returns
    -------
    list de float
        Les graduations, de la plus petite a la plus grande.
    """
    # on part de la puissance de 10 juste en dessous du minimum
    graduation = 1.0
    while graduation > minimum:
        graduation = graduation / 10.0
    while graduation * 10.0 <= minimum:
        graduation = graduation * 10.0
    # puis on monte jusqu'a depasser le maximum
    graduations = [graduation]
    while graduation < maximum:
        graduation = graduation * 10.0
        graduations.append(graduation)
    return graduations


def figure_preuve_sabotage(mesures, capteur, cycle, titre, mesures_x1000=None, mesures_effacees=None):
    """
    Le graphique de la preuve "le modele ne triche pas" : UN capteur du moteur, vol par vol.

    Avant le sabotage (mesures_x1000 et mesures_effacees valent None) : un seul panneau, les vols 1..t recus par le
    modele (bleu nuit), les vols suivants (gris, pas encore transmis) et le trait vertical "vol t : maintenant".
    Apres le sabotage : trois panneaux l'un sous l'autre, meme axe des vols :
    1. les vraies mesures ;
    2. les vols futurs multiplies par 1000. Sur un axe ordinaire, les vols 1..t seraient ecrases en une ligne
       plate tout en bas (47 contre 47 000) : on utilise donc un axe gradue 10, 100, 1 000, 10 000 (chaque
       graduation vaut 10 fois la precedente). Les vols 1..t gardent leur forme, et le futur saute d'un bloc
       de trois graduations, avec l'etiquette "x 1000" : on voit le saccage d'un coup d'oeil ;
    3. les vols futurs effaces : plus aucune courbe apres le vol t, zone marquee "mesures effacees".
    La zone des vols futurs sabotes est coloree en ambre dans les panneaux 2 et 3.

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les vraies mesures brutes du moteur ("time_cycles" et le capteur).
    capteur : str
        La colonne du capteur trace (ex. "sensor_11").
    cycle : int
        Le cycle t ("maintenant").
    titre : str
        Le titre de la figure (le nom du capteur).
    mesures_x1000, mesures_effacees : pandas.DataFrame ou None, optionnel
        Les mesures sabotees (`src.inference.saboter_futur`) ; None : graphique d'avant le sabotage.

    Returns
    -------
    plotly.graph_objects.Figure
        La figure.
    """
    cycle = int(cycle)
    dernier_cycle = int(mesures["time_cycles"].max())
    sabotage = mesures_x1000 is not None and mesures_effacees is not None

    # vols 1..t (recus par le modele) et vols suivants (le futur), pour les vraies mesures
    masque_passe = mesures["time_cycles"] <= cycle
    masque_futur = mesures["time_cycles"] >= cycle  # le vol t est repris pour que la courbe grise soit continue
    passe = mesures[masque_passe]
    futur = mesures[masque_futur]

    # panneaux : 1 avant le sabotage, 3 apres
    nb_panneaux = 1
    titres_panneaux = ["Les vraies mesures"]
    if sabotage:
        nb_panneaux = 3
        titres_panneaux = [
            "Les vraies mesures",
            "Sabotage 1 : vols futurs multipliés par 1 000",
            "Sabotage 2 : vols futurs effacés",
        ]
    fig = make_subplots(rows=nb_panneaux, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                        subplot_titles=titres_panneaux)

    # la courbe "recue par le modele" (bleu nuit), identique dans chaque panneau : le passe n'est jamais touche
    for numero in range(1, nb_panneaux + 1):
        fig.add_trace(go.Scatter(
            x=passe["time_cycles"], y=passe[capteur], mode="lines", name=f"Reçu par le modèle (vols 1 à {cycle})",
            line={"color": COULEUR_MESURES_RECUES, "width": 3}, legendgroup="recu", showlegend=(numero == 1),
            hovertemplate="vol %{x} : %{y:,.2f}<extra>reçu</extra>",
        ), row=numero, col=1)

    # panneau 1 : les vrais vols futurs, en gris pointille (pas encore transmis au modele)
    if cycle < dernier_cycle:
        fig.add_trace(go.Scatter(
            x=futur["time_cycles"], y=futur[capteur], mode="lines", name="Vols suivants (pas encore transmis)",
            line={"color": COULEUR_FUTUR_VRAI, "width": 2, "dash": "dot"}, legendgroup="futur",
            hovertemplate="vol %{x} : %{y:,.2f}<extra>pas encore transmis</extra>",
        ), row=1, col=1)

    # bornes communes des panneaux 1 et 3 (memes valeurs vraies) : on laisse 8 % de marge en haut et en bas
    valeur_min = float(mesures[capteur].min())
    valeur_max = float(mesures[capteur].max())
    marge = 0.08 * (valeur_max - valeur_min)
    if marge == 0:
        marge = 1.0
    fig.update_yaxes(range=[valeur_min - marge, valeur_max + marge], row=1, col=1)

    if sabotage and cycle < dernier_cycle:
        # panneau 2 : le futur multiplie par 1000 (ambre fonce), le vol t repris pour montrer le saut
        futur_x1000 = mesures_x1000[mesures_x1000["time_cycles"] > cycle]
        saut_x = [cycle]
        saut_y = [float(passe[capteur].iloc[-1])]
        for position in range(len(futur_x1000)):
            saut_x.append(int(futur_x1000["time_cycles"].iloc[position]))
            saut_y.append(float(futur_x1000[capteur].iloc[position]))
        fig.add_trace(go.Scatter(
            x=saut_x, y=saut_y, mode="lines", name="Vols futurs sabotés (× 1 000)",
            line={"color": COULEUR_SABOTAGE, "width": 3}, legendgroup="sabote",
            hovertemplate="vol %{x} : %{y:,.0f}<extra>saboté</extra>",
        ), row=2, col=1)

        # axe gradue 10, 100, 1 000... (logarithmique) si toutes les valeurs sont positives, sinon axe ordinaire
        minimum_2 = min(valeur_min, float(futur_x1000[capteur].min()))
        maximum_2 = max(valeur_max, float(futur_x1000[capteur].max()))
        # hauteur de l'etiquette "mesures x 1 000" : a mi-chemin entre les vraies valeurs et les valeurs sabotees
        hauteur_etiquette = (valeur_max + float(futur_x1000[capteur].min())) / 2.0
        if minimum_2 > 0:
            graduations = puissances_de_dix(minimum_2, maximum_2)
            fig.update_yaxes(type="log", tickvals=graduations, tickformat=",.0f", row=2, col=1)
            # sur un axe logarithmique, Plotly place les etiquettes en log10 de la valeur : le milieu "visuel"
            # entre deux valeurs est la moyenne de leurs log10
            hauteur_etiquette = (math.log10(valeur_max) + math.log10(float(futur_x1000[capteur].min()))) / 2.0

        # etiquette au centre de la zone sabotee, comme "mesures effacees" dans le panneau 3
        fig.add_annotation(
            x=(cycle + dernier_cycle) / 2.0, y=hauteur_etiquette, text="<b>mesures × 1 000</b>", showarrow=False,
            font={"color": COULEUR_SABOTAGE, "size": TAILLE_POLICE + 1}, row=2, col=1,
        )

        # panneau 3 : rien apres le vol t (mesures effacees), meme echelle que le panneau 1
        fig.update_yaxes(range=[valeur_min - marge, valeur_max + marge], row=3, col=1)
        fig.add_annotation(
            x=(cycle + dernier_cycle) / 2.0, y=(valeur_min + valeur_max) / 2.0, text="<b>mesures effacées</b>",
            showarrow=False, font={"color": COULEUR_SABOTAGE, "size": TAILLE_POLICE + 1}, row=3, col=1,
        )

        # fond ambre sur les vols futurs sabotes (panneaux 2 et 3)
        for numero in [2, 3]:
            fig.add_vrect(x0=cycle + 0.5, x1=dernier_cycle + 0.5, fillcolor=COULEUR_ZONE_SABOTEE, opacity=0.25,
                          line_width=0, row=numero, col=1)

    # trait vertical "vol t : maintenant" dans chaque panneau, legende du trait sur le premier seulement
    for numero in range(1, nb_panneaux + 1):
        if numero == 1:
            # premier panneau : le trait et sa legende
            fig.add_vline(x=cycle, line_dash="dash", line_color="#333333", line_width=2, row=numero, col=1,
                          annotation_text=f"vol {cycle} : maintenant", annotation_position="top left",
                          annotation_font={"size": TAILLE_POLICE - 1, "color": "#333333"})
        else:
            # panneaux suivants : le trait seul (sans texte, Plotly ecrirait "new text")
            fig.add_vline(x=cycle, line_dash="dash", line_color="#333333", line_width=2, row=numero, col=1)

    # style commun ; hauteur selon le nombre de panneaux ; axe des vols : toute la duree du moteur
    hauteur = 340
    if sabotage:
        hauteur = 720
    appliquer_style(fig, titre, "", "", hauteur=hauteur)
    fig.update_xaxes(range=[0, dernier_cycle + max(3, 0.02 * dernier_cycle)])
    fig.update_xaxes(title_text="Vol (cycle)", row=nb_panneaux, col=1)
    # legende sous le graphique : plus pres de l'axe quand la figure est haute (3 panneaux)
    position_legende = -0.25
    if sabotage:
        position_legende = -0.12
    fig.update_layout(legend={"y": position_legende})
    # titres des panneaux un peu plus petits que le titre de la figure, alignes a gauche
    for annotation in fig.layout.annotations:
        if annotation.text in titres_panneaux:
            annotation.update(x=0.0, xanchor="left", font={"size": TAILLE_POLICE})
    return fig


# ---------------------------------------------------------------------------------------------------
# Page "Comparer les modeles"
# ---------------------------------------------------------------------------------------------------

def figure_comparaison(tableau, titres):
    """
    Une rangee de quatre petits diagrammes en barres (une barre par modele, sa couleur fixe), un par metrique.

    Parameters
    ----------
    tableau : pandas.DataFrame
        Le resultat de `tableau_comparaison_sous_jeu` (colonnes modele, nom_affiche et les metriques).
    titres : dict
        colonne de metrique -> titre du diagramme, dans l'ordre d'affichage.

    Returns
    -------
    plotly.graph_objects.Figure
        La figure.
    """
    colonnes = list(titres.keys())
    noms_titres = []
    for colonne in colonnes:
        noms_titres.append(titres[colonne])
    fig = make_subplots(rows=1, cols=len(colonnes), subplot_titles=noms_titres, horizontal_spacing=0.07)
    formats = {"rmse": "%{y:.2f}", "score_nasa": "%{y:,.0f}"}

    for position in range(len(tableau)):
        modele = tableau["modele"].iloc[position]
        nom = tableau["nom_affiche"].iloc[position]
        for numero in range(len(colonnes)):
            colonne = colonnes[numero]
            format_valeur = formats.get(colonne, "%{y:.0f}")
            fig.add_trace(go.Bar(
                x=[nom], y=[float(tableau[colonne].iloc[position])], name=nom, marker_color=couleur_modele(modele),
                legendgroup=modele, showlegend=False, texttemplate=format_valeur, textposition="outside",
                cliponaxis=False, hovertemplate=f"{nom}<br>" + format_valeur + "<extra></extra>",
            ), row=1, col=numero + 1)

    appliquer_style(fig, "", "", "", hauteur=360)
    fig.update_layout(margin={"l": 40, "r": 20, "t": 50, "b": 40}, bargap=0.25)
    fig.update_xaxes(showticklabels=True, tickfont={"size": TAILLE_POLICE - 4})
    fig.update_yaxes(rangemode="tozero")
    return fig


def figure_lstm_graines(tableau, titres):
    """
    Encadre « LSTM : 1 reseau ou 5 ? » : un point par graine (LSTM seul) et la moyenne des 5 en evidence.

    Une rangee de petits diagrammes, un par metrique. Chaque graine est un point gris, sauf celle du LSTM seul de
    la demo (couleur de "lstm_1_reseau") ; la moyenne des 5 est un grand losange a la couleur de "lstm", avec
    une ligne horizontale en pointilles a sa hauteur (on voit d'un coup d'oeil les graines au-dessus et en dessous).

    Parameters
    ----------
    tableau : pandas.DataFrame
        Le resultat de `src.donnees_demo.tableau_lstm_par_graine` (colonnes libelle, est_moyenne, dans_la_demo
        et les metriques).
    titres : dict
        colonne de metrique -> titre du diagramme, dans l'ordre d'affichage.

    Returns
    -------
    plotly.graph_objects.Figure
        La figure.
    """
    colonnes = list(titres.keys())
    noms_titres = []
    for colonne in colonnes:
        noms_titres.append(titres[colonne])
    fig = make_subplots(rows=1, cols=len(colonnes), subplot_titles=noms_titres, horizontal_spacing=0.08)
    formats = {"rmse": "%{y:.2f}", "score_nasa": "%{y:,.0f}"}  # les autres metriques : entiers

    for numero in range(len(colonnes)):
        colonne = colonnes[numero]
        format_valeur = formats.get(colonne, "%{y:.0f}")
        for position in range(len(tableau)):
            ligne = tableau.iloc[position]
            libelle = str(ligne["libelle"])
            valeur = float(ligne[colonne])
            if bool(ligne["est_moyenne"]):
                # la moyenne des 5 : grand losange violet (couleur du modele "lstm") et ligne de reference
                couleur = couleur_modele("lstm")
                symbole = "diamond"
                taille = 20
                fig.add_hline(y=valeur, line_dash="dot", line_color=couleur, line_width=1.5, row=1, col=numero + 1)
            elif str(ligne["dans_la_demo"]) != "":
                # la graine du LSTM seul de la demo : sa couleur fixe
                couleur = couleur_modele("lstm_1_reseau")
                symbole = "circle"
                taille = 15
            else:
                # les autres graines : gris
                couleur = COULEUR_GRAINE_AUTRE
                symbole = "circle"
                taille = 13
            fig.add_trace(go.Scatter(
                x=[libelle], y=[valeur], mode="markers+text", showlegend=False, text=[valeur],
                texttemplate=format_valeur, textposition="top center", cliponaxis=False,
                marker={"color": couleur, "size": taille, "symbol": symbole, "line": {"color": "white", "width": 1.5}},
                hovertemplate=f"{libelle}<br>" + format_valeur + "<extra></extra>",
            ), row=1, col=numero + 1)

    appliquer_style(fig, "", "", "", hauteur=340)
    fig.update_layout(margin={"l": 40, "r": 20, "t": 50, "b": 40})
    fig.update_xaxes(showticklabels=True, tickfont={"size": TAILLE_POLICE - 5}, tickangle=-35)
    fig.update_yaxes(rangemode="tozero")
    return fig


# ---------------------------------------------------------------------------------------------------
# Page "Explorer les signaux"
# ---------------------------------------------------------------------------------------------------

def figure_signal(cycles, valeurs, nom, couleur, titre, titre_y, plafond=None):
    """
    Une courbe au fil des cycles (signal brut d'un capteur, signal prepare ou RUL plafonnee d'un moteur).

    Parameters
    ----------
    cycles : array-like
        Les numeros de cycle (axe horizontal).
    valeurs : array-like
        La valeur a chaque cycle (meme longueur que cycles).
    nom : str
        Le nom de la courbe (info-bulle et legende).
    couleur : str
        La couleur de la courbe (hexadecimal).
    titre : str
        Le titre de la figure.
    titre_y : str
        Le titre de l'axe vertical (avec l'unite).
    plafond : float ou None, optionnel
        Si donne, trace une ligne horizontale en tirets gris a cette valeur (le plafond de la RUL).

    Returns
    -------
    plotly.graph_objects.Figure
        La figure.
    """
    # une seule courbe : le signal du moteur au fil des cycles
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cycles, y=valeurs, mode="lines", name=nom, line={"color": couleur, "width": 2.5}))
    # trait horizontal du plafond de la RUL, si demande
    if plafond is not None:
        fig.add_hline(
            y=plafond, line_dash="dash", line_color=COULEUR_VERITE_PLAFONNEE, line_width=1.5,
            annotation_text=f"plafond : {plafond:g} cycles", annotation_position="top right",
            annotation_font={"color": COULEUR_VERITE_PLAFONNEE, "size": TAILLE_POLICE - 2},
        )
    # style commun a toutes les figures de l'application, sans legende (une seule courbe)
    appliquer_style(fig, titre, "Cycle", titre_y, hauteur=340)
    fig.update_layout(showlegend=False)
    return fig
