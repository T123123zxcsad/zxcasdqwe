import os
import json
import gradio as gr

from collections import OrderedDict
from pathlib import Path
from glob import glob
from PIL import Image, UnidentifiedImageError

from modules.call_queue import wrap_gradio_gpu_call
from modules import ui

from tagger import format, utils
from tagger.utils import split_str
from tagger.interrogator import Interrogator

def unload_interrogators():
    unloaded_models = 0

    for interrogator in utils.interrogators.values():
        if interrogator.unload():
            unloaded_models += 1

    return [f"Successfully unload {unloaded_models} model(s)"]

def format_prompt_output(tags, postprocess_opts, negative_tags=None):
    processed_tags = Interrogator.postprocess_tags(
        tags,
        *postprocess_opts
    )

    prompt_text = Interrogator.format_prompt_sections(
        list(processed_tags.keys()),
        negative_tags=negative_tags
    )

    return processed_tags, prompt_text
def remove_duplicate_prompt_terms(text):
    """
    Deduplicate comma-separated terms in batch output.
    Positive and negative terms are deduplicated separately.
    """
    lines = []
    seen_by_section = {
        "positive": set(),
        "negative": set(),
        "other": set(),
    }

    for line in str(text).splitlines():
        line = line.strip()

        if not line:
            continue

        lower_line = line.casefold()

        if lower_line.startswith("positive:"):
            section = "positive"
            label = "positive:"
            content = line[len(label):].strip()
        elif lower_line.startswith("negative:"):
            section = "negative"
            label = "negative:"
            content = line[len(label):].strip()
        else:
            section = "other"
            label = ""
            content = line

        seen = seen_by_section[section]
        unique_terms = []

        for term in content.split(","):
            term = term.strip()

            if not term:
                continue

            normalized = " ".join(term.split()).casefold()

            if normalized in seen:
                continue

            seen.add(normalized)
            unique_terms.append(term)

        joined_terms = ", ".join(unique_terms)

        if label:
            lines.append(f"{label} {joined_terms}".rstrip())
        else:
            lines.append(joined_terms)

    return "\n".join(lines)

def on_interrogate(
        image: Image,
        batch_input_glob: str,
        batch_input_recursive: bool,
        batch_output_dir: str,
        batch_output_filename_format: str,
        batch_output_action_on_conflict: str,
        batch_remove_duplicated_tag: bool,
        batch_output_save_json: bool,

        interrogator: str,
        threshold: float,
        additional_tags: str,
        exclude_tags: str,
        sort_by_alphabetical_order: bool,
        add_confident_as_weight: bool,
        replace_underscore: bool,
        replace_underscore_excludes: str,
        escape_tag: bool,

        unload_model_after_running: bool
):
    if interrogator not in utils.interrogators:
        return [
            "",
            None,
            None,
            f"'{interrogator}' is not a valid interrogator"
        ]

    interrogator: Interrogator = utils.interrogators[interrogator]

    postprocess_opts = (
        threshold,
        split_str(additional_tags),
        split_str(exclude_tags),
        sort_by_alphabetical_order,
        add_confident_as_weight,
        replace_underscore,
        split_str(replace_underscore_excludes),
        escape_tag
    )

    # Process a single image
    if image is not None:
        ratings, tags = interrogator.interrogate(image)

        _, prompt_text = format_prompt_output(
            tags,
            postprocess_opts,
            negative_tags=getattr(
                interrogator,
                "last_prompt_negative",
                []
            )
        )

        if unload_model_after_running:
            interrogator.unload()

        return [
            prompt_text,
            ratings,
            tags,
            ""
        ]

    # Process a batch
    batch_input_glob = (batch_input_glob or "").strip()
    batch_output_dir = (batch_output_dir or "").strip()
    batch_output_filename_format = (
        batch_output_filename_format or ""
    ).strip()

    if batch_input_glob != "":
        # Add a wildcard if no glob pattern was provided
        if not batch_input_glob.endswith("*"):
            if not batch_input_glob.endswith(os.sep):
                batch_input_glob += os.sep
            batch_input_glob += "*"

        # Resolve the input directory
        base_dir = batch_input_glob.replace("?", "*")
        base_dir = base_dir.split(os.sep + "*").pop(0)

        if not os.path.isdir(base_dir):
            return [
                "",
                None,
                None,
                "input path is not a directory"
            ]

        # Get supported image extensions
        supported_extensions = [
            extension
            for extension, image_format in (
                Image.registered_extensions().items()
            )
            if image_format in Image.OPEN
        ]

        paths = [
            Path(path)
            for path in glob(
                batch_input_glob,
                recursive=batch_input_recursive
            )
            if "." + path.split(".").pop().lower()
            in supported_extensions
        ]

        print(f"found {len(paths)} image(s)")

        for path in paths:
            try:
                image = Image.open(path)
            except UnidentifiedImageError:
                print(f"{path} is not a supported image type")
                continue

            # Determine the output directory
            base_dir_parts = Path(base_dir).parts

            if not base_dir_parts:
                print(f"Unable to determine base directory for {path}")
                continue

            base_dir_last = base_dir_parts[-1]

            try:
                base_dir_last_idx = path.parts.index(base_dir_last)
            except ValueError:
                print(
                    f"Unable to determine relative output path for {path}"
                )
                continue

            output_dir = (
                Path(batch_output_dir)
                if batch_output_dir
                else Path(base_dir)
            )

            output_dir = output_dir.joinpath(
                *path.parts[base_dir_last_idx + 1:]
            ).parent

            output_dir.mkdir(
                mode=0o777,
                parents=True,
                exist_ok=True
            )

            # Build the output filename
            format_info = format.Info(path, "txt")

            try:
                formatted_output_filename = format.pattern.sub(
                    lambda match: format.format(match, format_info),
                    batch_output_filename_format
                )
            except (TypeError, ValueError) as error:
                return [
                    "",
                    None,
                    None,
                    str(error)
                ]

            output_path = output_dir.joinpath(
                formatted_output_filename
            )

            existing_text = ""

            if output_path.is_file():
                existing_text = output_path.read_text(
                    errors="ignore"
                ).strip()

                if batch_output_action_on_conflict == "ignore":
                    print(f"skipping {path}")
                    continue

            # Run interrogation
            ratings, tags = interrogator.interrogate(image)

            processed_tags, prompt_text = format_prompt_output(
                tags,
                postprocess_opts
            )

            print(
                f"found {len(processed_tags)} tags "
                f"out of {len(tags)} from {path}"
            )

            # Merge text according to the conflict-handling option
            if batch_output_action_on_conflict == "copy":
                output_text = prompt_text

            elif batch_output_action_on_conflict == "prepend":
                output_text = "\n".join(
                    text
                    for text in (prompt_text, existing_text)
                    if text
                )

            else:
                # For append or the default option, add text after existing content
                output_text = "\n".join(
                    text
                    for text in (existing_text, prompt_text)
                    if text
                )

            if batch_remove_duplicated_tag:
                output_text = remove_duplicate_prompt_terms(
                    output_text
                )

            output_path.write_text(
                output_text,
                encoding="utf-8"
            )

            if batch_output_save_json:
                output_path.with_suffix(".json").write_text(
                    json.dumps([ratings, tags]),
                    encoding="utf-8"
                )

        print("all done :)")

    if unload_model_after_running:
        interrogator.unload()

    return [
        "",
        None,
        None,
        ""
    ]

def on_ui_tabs():
    with gr.Blocks(analytics_enabled=False) as tagger_interface:
        with gr.Row(equal_height=False):
            with gr.Column(variant="panel"):
                # Input components
                with gr.Tabs():
                    with gr.TabItem(label="Single process"):
                        image = gr.Image(
                            label="Source",
                            source="upload",
                            interactive=True,
                            type="pil"
                        )

                    with gr.TabItem(label="Batch from directory"):
                        batch_input_glob = utils.preset.component(
                            gr.Textbox,
                            label="Input directory",
                            placeholder=(
                                "/path/to/images or "
                                "/path/to/images/**/*"
                            )
                        )

                        batch_input_recursive = utils.preset.component(
                            gr.Checkbox,
                            label="Use recursive with glob pattern"
                        )

                        batch_output_dir = utils.preset.component(
                            gr.Textbox,
                            label="Output directory",
                            placeholder=(
                                "Leave blank to save images "
                                "to the same path."
                            )
                        )

                        batch_output_filename_format = (
                            utils.preset.component(
                                gr.Textbox,
                                label="Output filename format",
                                placeholder=(
                                    "Leave blank to use same "
                                    "filename as original."
                                ),
                                value="[name].[output_extension]"
                            )
                        )

                        import hashlib

                        with gr.Accordion(
                                label="Output filename formats",
                                open=False
                        ):
                            gr.Markdown(
                                value=f"""
                                ### Related to original file
                                - `[name]`: Original filename without extension
                                - `[extension]`: Original extension
                                - `[hash:<algorithms>]`: Original file's hash
                                  Available algorithms:
                                  `{', '.join(hashlib.algorithms_available)}`

                                ### Related to output file
                                - `[output_extension]`: Output extension
                                  (has no dot)

                                ## Examples
                                ### Original filename without extension
                                `[name].[output_extension]`

                                ### Original file's hash
                                `[hash:sha1].[output_extension]`
                                """
                            )

                        batch_output_action_on_conflict = (
                            utils.preset.component(
                                gr.Dropdown,
                                label="Action on existing caption",
                                value="ignore",
                                choices=[
                                    "ignore",
                                    "copy",
                                    "append",
                                    "prepend"
                                ]
                            )
                        )

                        batch_remove_duplicated_tag = (
                            utils.preset.component(
                                gr.Checkbox,
                                label="Remove duplicated tag"
                            )
                        )

                        batch_output_save_json = (
                            utils.preset.component(
                                gr.Checkbox,
                                label="Save with JSON"
                            )
                        )

                submit = gr.Button(
                    value="Interrogate",
                    variant="primary"
                )

                info = gr.HTML()

                # Preset selection
                with gr.Row(variant="compact"):
                    available_presets = utils.preset.list()

                    selected_preset = gr.Dropdown(
                        label="Preset",
                        choices=available_presets,
                        value=available_presets[0]
                    )

                    save_preset_button = gr.Button(
                        value=ui.save_style_symbol
                    )

                    ui.create_refresh_button(
                        selected_preset,
                        lambda: None,
                        lambda: {
                            "choices": utils.preset.list()
                        },
                        "refresh_preset"
                    )

                # Interrogator selection
                with gr.Column():
                    with gr.Row(variant="compact"):
                        interrogator_names = (
                            utils.refresh_interrogators()
                        )

                        interrogator = utils.preset.component(
                            gr.Dropdown,
                            label="Interrogator",
                            choices=interrogator_names,
                            value=(
                                None
                                if len(interrogator_names) < 1
                                else interrogator_names[-1]
                            )
                        )

                        ui.create_refresh_button(
                            interrogator,
                            lambda: None,
                            lambda: {
                                "choices": utils.refresh_interrogators()
                            },
                            "refresh_interrogator"
                        )

                    unload_all_models = gr.Button(
                        value="Unload all interrogate models"
                    )

                threshold = utils.preset.component(
                    gr.Slider,
                    label="Threshold",
                    minimum=0,
                    maximum=1,
                    value=0.35
                )

                additional_tags = utils.preset.component(
                    gr.Textbox,
                    label="Additional tags (split by comma)",
                    elem_id="additioanl-tags"
                )

                exclude_tags = utils.preset.component(
                    gr.Textbox,
                    label="Exclude tags (split by comma)",
                    elem_id="exclude-tags"
                )

                sort_by_alphabetical_order = (
                    utils.preset.component(
                        gr.Checkbox,
                        label="Sort by alphabetical order"
                    )
                )

                add_confident_as_weight = utils.preset.component(
                    gr.Checkbox,
                    label="Include confident of tags matches in results"
                )

                replace_underscore = utils.preset.component(
                    gr.Checkbox,
                    label="Use spaces instead of underscore",
                    value=True
                )

                replace_underscore_excludes = (
                    utils.preset.component(
                        gr.Textbox,
                        label="Excludes (split by comma)",
                        value=(
                            "0_0, (o)_(o), +_+, +_-, ._., "
                            "<o>_<o>, <|>_<|>, =_=, >_<, "
                            "3_3, 6_9, >_o, @_@, ^_^, o_o, "
                            "u_u, x_x, |_|, ||_||"
                        )
                    )
                )

                escape_tag = utils.preset.component(
                    gr.Checkbox,
                    label="Escape brackets"
                )

                unload_model_after_running = (
                    utils.preset.component(
                        gr.Checkbox,
                        label="Unload model after running"
                    )
                )

            # Output components
            with gr.Column(variant="panel"):
                tags = gr.Textbox(
                    label="Positive / Negative prompt",
                    placeholder=(
                        "Positive and negative prompts will appear here after interrogation"
                    ),
                    lines=6,
                    interactive=False
                )

                rating_confidents = gr.Label(
                    label="Rating confidents",
                    elem_id="rating-confidents"
                )

                tag_confidents = gr.Label(
                    label="Tag confidents",
                    elem_id="tag-confidents"
                )

        # Register UI events
        selected_preset.change(
            fn=utils.preset.apply,
            inputs=[selected_preset],
            outputs=[
                *utils.preset.components,
                info
            ]
        )

        save_preset_button.click(
            fn=utils.preset.save,
            inputs=[
                selected_preset,
                *utils.preset.components
            ],
            outputs=[info]
        )

        unload_all_models.click(
            fn=unload_interrogators,
            outputs=[info]
        )

        for event in [image.change, submit.click]:
            event(
                fn=wrap_gradio_gpu_call(on_interrogate),
                inputs=[
                    # Single-image input
                    image,

                    # See the English documentation and configuration for details.
                    batch_input_glob,
                    batch_input_recursive,
                    batch_output_dir,
                    batch_output_filename_format,
                    batch_output_action_on_conflict,
                    batch_remove_duplicated_tag,
                    batch_output_save_json,

                    # Interrogation options
                    interrogator,
                    threshold,
                    additional_tags,
                    exclude_tags,
                    sort_by_alphabetical_order,
                    add_confident_as_weight,
                    replace_underscore,
                    replace_underscore_excludes,
                    escape_tag,

                    unload_model_after_running
                ],
                outputs=[
                    tags,
                    rating_confidents,
                    tag_confidents,

                    # Runtime and GPU-memory information
                    info
                ]
            )

    return [
        (tagger_interface, "Tagger", "tagger")
    ]