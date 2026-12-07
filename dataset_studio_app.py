"""Streamlit UI for CaféVision Dataset Studio."""
from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import streamlit as st

from cafevision_dataset_studio.core import (
    CLASSES, DEFAULT_WORKSPACE, SOURCE_ORIGINS, atomic_json, dataset_location, dataset_statistics,
    export_dataset, ingest_image, ingest_video, list_videos, load_json, read_annotations,
    scene_is_suitable, set_frame_review, sync_source_registry, zip_export,
)

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
except ImportError:
    streamlit_image_coordinates = None

def bbox_preview(source: Path, boxes: list[dict], first_click=None, max_width: int = 960):
    with Image.open(source) as original:
        image = original.convert("RGB")
    original_width, original_height = image.size
    if image.width > max_width:
        scale = max_width / image.width
        image = image.resize((max_width, round(image.height * scale)))
    ratio_x = image.width / original_width
    ratio_y = image.height / original_height
    painter = ImageDraw.Draw(image)
    for i, item in enumerate(boxes, start=1):
        x1, y1, x2, y2 = item["bbox"]
        area = [round(x1 * ratio_x), round(y1 * ratio_y),
                round(x2 * ratio_x), round(y2 * ratio_y)]
        painter.rectangle(area, outline="#00E5FF", width=3)
        painter.text((area[0], max(0, area[1] - 14)), f"{i}. {item['class_name']}", fill="#00E5FF")
    if first_click:
        x, y = first_click
        x, y = int(x * ratio_x), int(y * ratio_y)
        painter.line((x - 8, y, x + 8, y), fill="#FFB000", width=3)
        painter.line((x, y - 8, x, y + 8), fill="#FFB000", width=3)
    return image, original_width / image.width, original_height / image.height


def render_import(base: Path):
    st.subheader("1 · Importer une vidéo autorisée")
    st.write("Les vidéos restent sur ta machine : seules des images échantillonnées sont conservées dans l'espace de travail.")
    with st.form("cafevision-dataset-studio-import-form"):
        local_path = st.text_input(
            "Chemin d'une vidéo locale (facultatif)",
            placeholder="videos/comptoir_01.mp4",
            key="cafevision-ds-local-video-path",
        )
        upload = st.file_uploader(
            "Ou transférer une vidéo",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            key="cafevision-ds-video-upload",
        )
        c1, c2 = st.columns(2)
        with c1:
            every_seconds = st.number_input(
                "Une image toutes les (secondes)", .1, 30., 1.0, step=.5,
                key="cafevision-ds-sample-interval",
            )
        with c2:
            max_frames = st.number_input(
                "Nombre maximal d'images extraites", 1, 1000, 120, step=10,
                key="cafevision-ds-max-frames",
            )
        authorized = st.checkbox(
            "Je dispose des droits et autorisations nécessaires pour traiter cette vidéo",
            key="cafevision-ds-authorized",
        )
        suitable = st.checkbox(
            "La scène contient clairement des récipients à détecter",
            key="cafevision-ds-suitable-counter",
        )
        source_origin = st.selectbox(
            "Origine de la vidéo",
            SOURCE_ORIGINS,
            format_func=lambda value: {
                "authorized_real": "Vidéo réelle autorisée",
                "synthetic_test": "Vidéo synthétique (test logiciel seulement)",
                "demonstration": "Vidéo de démonstration",
                "unverified": "Origine non vérifiée",
            }[value],
            key="cafevision-ds-source-origin",
        )
        usage_rights = st.text_input(
            "Origine précise et conditions d'utilisation",
            placeholder="Ex. vidéo interne autorisée par le café, accord du 2026-01-15",
            key="cafevision-ds-usage-rights",
        )
        recording_session_id = st.text_input(
            "Identifiant de session de tournage (facultatif)",
            help="Les vidéos d'une même session seront conservées dans le même split.",
            key="cafevision-ds-recording-session",
        )
        submitted = st.form_submit_button("Importer et extraire", type="primary")
    if submitted:
        if not authorized:
            st.error("Confirme d'abord les droits de traitement de la vidéo.")
            return
        if source_origin == "authorized_real" and not usage_rights.strip():
            st.error("Documente les droits d'utilisation avant l'import d'une vidéo réelle.")
            return
        try:
            if local_path.strip():
                source = Path(local_path.strip()).expanduser()
                meta = ingest_video(source, base, every_seconds=every_seconds,
                                    max_frames=int(max_frames), source_allowed=True,
                                    suitable_scene=suitable, source_origin=source_origin,
                                    usage_rights=usage_rights,
                                    recording_session_id=recording_session_id)
            elif upload is not None:
                if upload.size > 250 * 1024 * 1024:
                    st.error("Fichier > 250 Mo : utiliser le chemin local pour éviter la limite d'upload.")
                    return
                with tempfile.TemporaryDirectory() as temp:
                    source = Path(temp) / Path(upload.name).name
                    with source.open("wb") as f:
                        while piece := upload.read(1024 * 1024):
                            f.write(piece)
                    meta = ingest_video(source, base, every_seconds=every_seconds,
                                        max_frames=int(max_frames), source_allowed=True,
                                        suitable_scene=suitable, source_origin=source_origin,
                                        usage_rights=usage_rights,
                                        recording_session_id=recording_session_id)
            else:
                st.warning("Choisir un fichier ou renseigner un chemin.")
                return
        except Exception as exc:
            st.error(f"Import impossible : {exc}")
            return
        st.success(f"{meta['source_filename']} : {len(meta['frames'])} images disponibles ({meta['video_id']}).")
    st.caption("Des avertissements de flou/luminosité sont indicatifs : aucune image n'est éliminée automatiquement.")


def render_image_import(base: Path):
    st.subheader("Importer une image fixe")
    st.write("Une copie JPEG normalisée sera ajoutée au dossier local comme source à une seule image.")
    with st.form("cafevision-dataset-studio-image-import-form"):
        local_path = st.text_input(
            "Chemin d'une image locale (facultatif)",
            placeholder="images/exemple.jpg",
            key="cafevision-ds-local-image-path",
        )
        upload = st.file_uploader(
            "Ou transférer une image",
            type=["jpg", "jpeg", "png", "webp"],
            key="cafevision-ds-image-upload",
        )
        authorized = st.checkbox(
            "Je dispose des droits et autorisations nécessaires pour traiter cette image",
            key="cafevision-ds-image-authorized",
        )
        suitable = st.checkbox(
            "La scène contient clairement des récipients à détecter",
            key="cafevision-ds-image-suitable-counter",
        )
        source_origin = st.selectbox(
            "Origine de l'image",
            SOURCE_ORIGINS,
            index=SOURCE_ORIGINS.index("unverified"),
            format_func=lambda value: {
                "authorized_real": "Image réelle autorisée",
                "synthetic_test": "Image synthétique (test logiciel seulement)",
                "demonstration": "Image de démonstration",
                "unverified": "Origine non vérifiée",
            }[value],
            key="cafevision-ds-image-source-origin",
        )
        usage_rights = st.text_input(
            "Origine précise et conditions d'utilisation",
            placeholder="Ex. image personnelle autorisée pour le dataset",
            key="cafevision-ds-image-usage-rights",
        )
        recording_session_id = st.text_input(
            "Identifiant de session de tournage (facultatif)",
            key="cafevision-ds-image-recording-session",
        )
        submitted = st.form_submit_button("Importer l'image")
    if not submitted:
        return
    if not authorized:
        st.error("Confirme d'abord les droits de traitement de l'image.")
        return
    if source_origin == "authorized_real" and not usage_rights.strip():
        st.error("Documente les droits d'utilisation avant l'import d'une image réelle.")
        return
    try:
        if local_path.strip():
            source = Path(local_path.strip()).expanduser()
            meta = ingest_image(
                source, base, source_allowed=True, suitable_scene=suitable,
                source_origin=source_origin, usage_rights=usage_rights,
                recording_session_id=recording_session_id,
            )
        elif upload is not None:
            if upload.size > 250 * 1024 * 1024:
                st.error("Fichier > 250 Mo : utiliser le chemin local pour éviter la limite d'upload.")
                return
            with tempfile.TemporaryDirectory() as temp:
                source = Path(temp) / Path(upload.name).name
                with source.open("wb") as file:
                    while piece := upload.read(1024 * 1024):
                        file.write(piece)
                meta = ingest_image(
                    source, base, source_allowed=True, suitable_scene=suitable,
                    source_origin=source_origin, usage_rights=usage_rights,
                    recording_session_id=recording_session_id,
                )
        else:
            st.warning("Choisir un fichier ou renseigner un chemin.")
            return
    except Exception as exc:
        st.error(f"Import impossible : {exc}")
        return
    st.success(f"{meta['source_filename']} : image ajoutée ({meta['video_id']}).")


def render_annotation(base: Path):
    st.subheader("2 · Vérifier et annoter les images")
    videos = list_videos(base)
    if not videos:
        st.info("Importer une première vidéo pour commencer.")
        return
    mapping = {m["video_id"]: m for m in videos}
    selected = st.selectbox("Source", list(mapping),
                            format_func=lambda v: f"{mapping[v]['source_filename']} ({len(mapping[v]['frames'])} images)",
                            key="cafevision-ds-source-video")
    meta = mapping[selected]
    if not meta["frames"]:
        st.warning("Aucune image extraite pour cette vidéo.")
        return
    scene_suitable = scene_is_suitable(meta)
    flag = st.checkbox(
        "Scène adaptée à la détection des récipients",
        value=scene_suitable,
        key=f"cafevision-ds-valid_{selected}",
    )
    if flag != scene_suitable or "suitable_scene" not in meta:
        meta.pop("suitable_counter", None)
        meta["suitable_scene"] = flag
        atomic_json(dataset_location(base, selected) / "metadata.json", meta)
        sync_source_registry(base, meta)
        st.info("Statut du cadrage mis à jour.")
    frames = meta["frames"]
    f_names = [f["file"] for f in frames]
    filename = st.selectbox("Image à annoter", f_names,
                            format_func=lambda name: f"{name} | {next(x['time_s'] for x in frames if x['file'] == name):.2f}s",
                            key="cafevision-ds-frame")
    frame_info = next(f for f in frames if f["file"] == filename)
    quality = frame_info["quality"]
    st.caption(f"Frame {frame_info['frame_index']} • {frame_info['width']}×{frame_info['height']} • "
               f"Luminosité : {quality['luminosity']} • Netteté indicative : {quality['laplacian_var']}")
    if quality["warnings"]:
        st.warning("Qualité de l'image : " + ", ".join(quality["warnings"]))
    annotations = read_annotations(base, selected).get("frames", {})
    existing = annotations.get(filename, {"reviewed": False, "boxes": []})
    boxes = list(existing.get("boxes", []))
    draw_key = f"cafevision-ds-{selected}:{filename}"
    # A single component key avoids an unregistered component on every rerun.
    # Reset click de-duplication and any old point when navigating between frames.
    if st.session_state.get("cafevision-ds-active-image") != draw_key:
        previous = st.session_state.get("cafevision-ds-active-image")
        if previous:
            st.session_state.pop(f"anchor_{previous}", None)
        st.session_state.pop("cafevision-ds-last-click", None)
        st.session_state["cafevision-ds-active-image"] = draw_key
    # A previously selected anchor must not transfer to another frame.
    anchor = st.session_state.get(f"anchor_{draw_key}")
    image_path = dataset_location(base, selected) / "frames" / filename
    col_image, col_control = st.columns([2, 1])
    with col_control:
        selected_class = st.selectbox(
            "Classe du contenant",
            CLASSES,
            format_func=lambda value: {
                "glass": "Verre",
                "cup": "Tasse / mug",
                "bottle": "Bouteille",
            }[value],
            key="cafevision-ds-class",
        )
        st.caption(
            "Repère : verre/tumbler, tasse ou mug, bouteille à goulot. "
            "Classe selon la forme du récipient, pas sa couleur."
        )
        st.caption("Définis une boîte avec deux clics : coin supérieur gauche puis coin inférieur droit (ou deux coins opposés).")
        if st.button("Annuler le premier point", key=f"reset_{draw_key}"):
            st.session_state.pop(f"anchor_{draw_key}", None)
            st.rerun()
        st.write("Statut :", "**revue**" if existing.get("reviewed") else "à vérifier")
        if st.button("✓ Marquer cette image comme revue", key=f"review_{draw_key}", type="primary"):
            set_frame_review(base, selected, filename, reviewed=True, boxes=boxes)
            st.success("Annotation humaine enregistrée (0 boîte accepté = négatif explicite).")
            st.rerun()
        if st.button("Marquer à revoir", key=f"unreview_{draw_key}"):
            set_frame_review(base, selected, filename, reviewed=False, boxes=boxes)
            st.rerun()
        st.markdown("**Boîtes enregistrées**")
        if not boxes:
            st.caption("Aucune boîte : clique deux fois sur l'image, ou utilise les coordonnées manuelles.")
        for ix, box in enumerate(boxes):
            short = f"{ix+1}: {box['class_name']} {list(map(round, box['bbox']))}"
            st.write(short)
            with st.expander(f"Modifier la boîte #{ix+1}"):
                edit_class = st.selectbox(
                    f"Classe #{ix+1}", CLASSES,
                    index=CLASSES.index(box["class_name"]),
                    key=f"cafevision-ds-edit-class_{draw_key}_{ix}",
                )
                edit_columns = st.columns(4)
                edit_values = []
                labels = ("x1", "y1", "x2", "y2")
                limits = (frame_info["width"], frame_info["height"],
                          frame_info["width"], frame_info["height"])
                for column, label, limit, value in zip(
                    edit_columns, labels, limits, box["bbox"]
                ):
                    with column:
                        edit_values.append(st.number_input(
                            f"{label} #{ix+1}", 0, limit, int(value),
                            key=f"cafevision-ds-edit-{label}_{draw_key}_{ix}",
                        ))
                if st.button("Enregistrer la modification", key=f"saveedit_{draw_key}_{ix}"):
                    try:
                        boxes[ix] = {
                            "bbox": edit_values,
                            "class_name": edit_class,
                        }
                        set_frame_review(base, selected, filename, reviewed=False, boxes=boxes)
                        st.rerun()
                    except (KeyError, TypeError, ValueError) as exc:
                        st.error(f"Modification refusée : {exc}")
            if st.button(f"Supprimer #{ix+1}", key=f"remove_{draw_key}_{ix}"):
                boxes.pop(ix)
                set_frame_review(base, selected, filename, reviewed=False, boxes=boxes)
                st.rerun()
    with col_image:
        preview, x_scale, y_scale = bbox_preview(image_path, boxes, anchor)
        if streamlit_image_coordinates is not None:
            result = streamlit_image_coordinates(
                preview,
                key="cafevision-ds-click",
                width=preview.width,
            )
            last_click = st.session_state.get("cafevision-ds-last-click")
            if (result is not None and "x" in result and "y" in result
                    and result.get("unix_time") != last_click):
                st.session_state["cafevision-ds-last-click"] = result.get("unix_time")
                px = min(frame_info["width"], max(0, float(result["x"]) * x_scale))
                py = min(frame_info["height"], max(0, float(result["y"]) * y_scale))
                if anchor is None:
                    st.session_state[f"anchor_{draw_key}"] = (px, py)
                else:
                    x1, x2 = sorted([anchor[0], px]); y1, y2 = sorted([anchor[1], py])
                    st.session_state.pop(f"anchor_{draw_key}", None)
                    if x2 - x1 >= 2 and y2 - y1 >= 2:
                        boxes.append({"bbox": [x1, y1, x2, y2], "class_name": selected_class})
                        set_frame_review(base, selected, filename, reviewed=False, boxes=boxes)
                    else:
                        st.warning("Boîte trop petite : recommence.")
                st.rerun()
        else:
            st.image(preview, caption="Installer streamlit-image-coordinates pour annoter en cliquant")
        with st.expander("Alternative : saisir les coordonnées des boîtes"):
            w, h = frame_info["width"], frame_info["height"]
            ca, cb, cc, cd = st.columns(4)
            with ca: x1 = st.number_input("x1", 0, w, 0, key=f"cafevision-ds-x1_{draw_key}")
            with cb: y1 = st.number_input("y1", 0, h, 0, key=f"cafevision-ds-y1_{draw_key}")
            with cc: x2 = st.number_input("x2", 0, w, w, key=f"cafevision-ds-x2_{draw_key}")
            with cd: y2 = st.number_input("y2", 0, h, h, key=f"cafevision-ds-y2_{draw_key}")
            if st.button("Ajouter la boîte manuellement", key=f"addmanual_{draw_key}"):
                try:
                    boxes.append({"bbox": [x1, y1, x2, y2], "class_name": selected_class})
                    set_frame_review(base, selected, filename, reviewed=False, boxes=boxes)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
    st.caption("Ces boîtes décrivent des contenants, pas le contenu (expresso/thé) ni un service comptable.")


def render_export(base: Path):
    st.subheader("3 · Exporter pour l'entraînement et le benchmark")
    stats = dataset_statistics(base)
    a, b, c, d = st.columns(4)
    a.metric("Sources", stats["videos"])
    b.metric("Sources pertinentes", stats["suitable_sources"])
    c.metric("Images extraites", stats["extracted_frames"])
    d.metric("Images revues", stats["reviewed_frames"])
    st.write("Annotations humaines par classe :", stats["per_class"] or "aucune")
    st.write("Images revues sans objet :", stats["reviewed_empty"])
    st.write("Images non vérifiées :", stats["unreviewed_frames"])
    st.write("Boîtes annotées :", stats["bounding_boxes"])
    st.write("Groupes source / tournage :", stats["source_video_groups"])
    st.write("Origines des sources :", stats["source_origins"] or "aucune")
    st.write("Images manquantes/corrompues :", stats["corrupt_or_missing_images"])
    if stats["near_duplicate_video_pairs"]:
        st.warning(
            "Sources probablement similaires : "
            + str(stats["near_duplicate_video_pairs"])
            + " — elles sont regroupées dans le même split; vérifie leur provenance."
        )
    qc = stats
    with st.expander("DATASET QUALITY CONTROL — détails"):
        st.write({
            "images annotées": qc["annotated_frames"],
            "images négatives vérifiées": qc["negative_frames"],
            "images non vérifiées": qc["unverified_frames"],
            "boîtes invalides": qc["invalid_boxes"],
            "classes inconnues": qc["unknown_categories"],
            "annotations dupliquées": qc["duplicate_annotations"],
            "droits de toutes les sources vérifiés": qc["source_rights_verified"],
            "prérequis du dataset v1 satisfaits": qc["production_eligible"],
        })
        if qc["warnings"]:
            for warning in qc["warnings"]:
                st.warning(warning)
        else:
            st.success("Aucun avertissement de qualité détecté.")
    st.warning(
        "Les splits groupent les sources par SHA-256, session déclarée et similarité "
        "perceptuelle d'images échantillonnées. Vérifie manuellement la provenance : "
        "des réencodages ou des scènes liées peuvent rester indétectés."
    )
    with st.form("cafevision-dataset-studio-export-form"):
        dest = st.text_input(
            "Dossier de sortie (extérieur au dossier de travail)",
            "exports/cafevision_detection_v1",
            key="cafevision-ds-export-destination",
        )
        seed = st.number_input(
            "Seed reproductible", 0, 9999999, 42,
            key="cafevision-ds-export-seed",
        )
        include_unsuitable = st.checkbox(
            "Inclure exceptionnellement les scènes non validées (déconseillé)",
            key="cafevision-ds-include-unsuitable",
        )
        submitted = st.form_submit_button("Exporter YOLO + COCO", type="primary")
    if submitted:
        try:
            root = Path(dest).expanduser()
            report = export_dataset(base, root, seed=int(seed), include_unsuitable=include_unsuitable)
        except Exception as exc:
            st.error(f"Export refusé : {exc}")
        else:
            st.success(f"{report['total_images']} images exportées, réparties par source : {report['image_counts']}")
            st.code(str(root.resolve() / "data.yaml"), language=None)
            st.caption("Les exports COCO sont dans annotations/ ; le rapport détaillé est dataset_report.json.")
            try:
                zip_file = zip_export(root, root.with_suffix(".zip"))
                if zip_file.stat().st_size <= 150 * 1024 * 1024:
                    with zip_file.open("rb") as f:
                        st.download_button(
                            "Télécharger l'archive ZIP",
                            data=f,
                            file_name=zip_file.name,
                            mime="application/zip",
                            key="cafevision-ds-download-zip",
                        )
                else:
                    st.warning("Archive >150 Mo : récupère-la directement dans le dossier local.")
            except Exception as exc:
                st.warning(f"ZIP non créé : {exc}")
    st.info("Pour évaluer les franchissements (Phase 2.4), utiliser le Ground Truth événementiel du dashboard CaféVision : les boîtes de ce studio ne le remplacent pas.")
    if stats["source_origins"].get("synthetic_test", 0):
        st.caption("Les sources synthétiques sont réservées aux tests logiciels; elles ne valident pas la performance des modèles.")


def render_dataset_studio():
    st.title("CaféVision AI · Dataset Studio")
    st.caption("Phase 2.6 — images et annotations humaines pour détecter les contenants | 100 % local")
    base = Path(st.sidebar.text_input(
        "Dossier de travail local",
        str(DEFAULT_WORKSPACE),
        key="cafevision-ds-workspace",
    )).expanduser()
    st.sidebar.markdown("**Objectif** : importer des vidéos et images, distinguer les verres, tasses et bouteilles, annoter les boîtes, exporter YOLO et COCO.")
    st.sidebar.warning("N'importe pas de média sans autorisation. Les exports peuvent contenir des personnes : applique les règles de protection des données.")
    section = st.radio(
        "Sections Dataset Studio",
        ["Importer", "Annoter", "Exporter / Qualité"],
        horizontal=True,
        label_visibility="collapsed",
        key="cafevision-ds-section",
    )
    if section == "Importer":
        render_import(base)
        render_image_import(base)
    elif section == "Annoter":
        render_annotation(base)
    else:
        render_export(base)


def main():
    st.set_page_config(page_title="CaféVision | Dataset Studio", page_icon="📦", layout="wide")
    render_dataset_studio()


if __name__ == "__main__":
    main()
