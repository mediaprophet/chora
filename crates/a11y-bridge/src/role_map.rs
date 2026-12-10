use accesskit::Role;
use dom_core::ElementData;

/// Maps an explicit WAI-ARIA `role=` attribute value or HTML5 element tag/attributes
/// to `(accesskit::Role, Option<usize>)` (where the second item is heading `level`).
pub fn resolve_element_role(el: &ElementData) -> (Role, Option<usize>) {
    if let Some(aria_role) = el.attr("role") {
        for token in aria_role.split_ascii_whitespace() {
            if let Some(mapped) = map_aria_role(token) {
                let level = if mapped == Role::Heading {
                    parse_aria_level(el).or_else(|| html_heading_level(&el.tag_name))
                } else {
                    None
                };
                return (mapped, level);
            }
        }
    }

    let tag = el.tag_name.to_ascii_lowercase();
    match tag.as_str() {
        "html" | "body" => (Role::RootWebArea, None),
        "h1" => (Role::Heading, Some(1)),
        "h2" => (Role::Heading, Some(2)),
        "h3" => (Role::Heading, Some(3)),
        "h4" => (Role::Heading, Some(4)),
        "h5" => (Role::Heading, Some(5)),
        "h6" => (Role::Heading, Some(6)),
        "a" if el.attr("href").is_some() => (Role::Link, None),
        "button" => (Role::Button, None),
        "input" => (map_input_type(el.attr("type")), None),
        "textarea" => (Role::MultilineTextInput, None),
        "select" => (Role::ComboBox, None),
        "option" => (Role::ListBoxOption, None),
        "label" => (Role::Label, None),
        "nav" => (Role::Navigation, None),
        "main" => (Role::Main, None),
        "header" => (Role::Header, None),
        "footer" => (Role::Footer, None),
        "aside" => (Role::Complementary, None),
        "article" => (Role::Article, None),
        "section" => {
            if el.attr("aria-label").is_some() || el.attr("aria-labelledby").is_some() {
                (Role::Region, None)
            } else {
                (Role::Section, None)
            }
        }
        "form" => (Role::Form, None),
        "search" => (Role::Search, None),
        "table" => (Role::Table, None),
        "tr" => (Role::Row, None),
        "th" => (Role::ColumnHeader, None),
        "td" => (Role::Cell, None),
        "caption" => (Role::Caption, None),
        "ul" | "ol" => (Role::List, None),
        "li" => (Role::ListItem, None),
        "dl" => (Role::DescriptionList, None),
        "dt" => (Role::Term, None),
        "dd" => (Role::Definition, None),
        "p" => (Role::Paragraph, None),
        "blockquote" => (Role::Blockquote, None),
        "pre" | "code" => (Role::Code, None),
        "img" => (Role::Image, None),
        "figure" => (Role::Figure, None),
        "figcaption" => (Role::FigureCaption, None),
        "canvas" => (Role::Canvas, None),
        "svg" => (Role::SvgRoot, None),
        "dialog" => (Role::Dialog, None),
        "details" => (Role::Details, None),
        "meter" => (Role::Meter, None),
        "progress" => (Role::ProgressIndicator, None),
        "strong" | "b" => (Role::Strong, None),
        "em" | "i" => (Role::Emphasis, None),
        "mark" => (Role::Mark, None),
        "time" => (Role::Time, None),
        "abbr" => (Role::Abbr, None),
        _ => (Role::GenericContainer, None),
    }
}

fn map_input_type(ty: Option<&str>) -> Role {
    match ty.unwrap_or("text").trim().to_ascii_lowercase().as_str() {
        "checkbox" => Role::CheckBox,
        "radio" => Role::RadioButton,
        "search" => Role::SearchInput,
        "email" => Role::EmailInput,
        "number" => Role::NumberInput,
        "password" => Role::PasswordInput,
        "url" => Role::UrlInput,
        "tel" => Role::PhoneNumberInput,
        "date" => Role::DateInput,
        "time" => Role::TimeInput,
        "datetime-local" => Role::DateTimeInput,
        "month" => Role::MonthInput,
        "week" => Role::WeekInput,
        "range" => Role::Slider,
        "color" => Role::ColorWell,
        "button" | "submit" | "reset" => Role::Button,
        _ => Role::TextInput,
    }
}

fn html_heading_level(tag: &str) -> Option<usize> {
    match tag.to_ascii_lowercase().as_str() {
        "h1" => Some(1),
        "h2" => Some(2),
        "h3" => Some(3),
        "h4" => Some(4),
        "h5" => Some(5),
        "h6" => Some(6),
        _ => None,
    }
}

fn parse_aria_level(el: &ElementData) -> Option<usize> {
    el.attr("aria-level")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&l| l > 0)
}

fn map_aria_role(role: &str) -> Option<Role> {
    match role.to_ascii_lowercase().as_str() {
        "alert" => Some(Role::Alert),
        "alertdialog" => Some(Role::AlertDialog),
        "application" => Some(Role::Application),
        "article" => Some(Role::Article),
        "banner" => Some(Role::Banner),
        "button" => Some(Role::Button),
        "cell" => Some(Role::Cell),
        "checkbox" => Some(Role::CheckBox),
        "columnheader" => Some(Role::ColumnHeader),
        "combobox" => Some(Role::ComboBox),
        "complementary" => Some(Role::Complementary),
        "contentinfo" => Some(Role::ContentInfo),
        "definition" => Some(Role::Definition),
        "dialog" => Some(Role::Dialog),
        "document" => Some(Role::Document),
        "feed" => Some(Role::Feed),
        "figure" => Some(Role::Figure),
        "form" => Some(Role::Form),
        "grid" => Some(Role::Grid),
        "gridcell" => Some(Role::GridCell),
        "group" => Some(Role::Group),
        "heading" => Some(Role::Heading),
        "img" => Some(Role::Image),
        "link" => Some(Role::Link),
        "list" => Some(Role::List),
        "listbox" => Some(Role::ListBox),
        "listitem" => Some(Role::ListItem),
        "log" => Some(Role::Log),
        "main" => Some(Role::Main),
        "menu" => Some(Role::Menu),
        "menubar" => Some(Role::MenuBar),
        "menuitem" => Some(Role::MenuItem),
        "menuitemcheckbox" => Some(Role::MenuItemCheckBox),
        "menuitemradio" => Some(Role::MenuItemRadio),
        "meter" => Some(Role::Meter),
        "navigation" => Some(Role::Navigation),
        "none" | "presentation" => Some(Role::GenericContainer),
        "note" => Some(Role::Note),
        "option" => Some(Role::ListBoxOption),
        "progressbar" => Some(Role::ProgressIndicator),
        "radio" => Some(Role::RadioButton),
        "radiogroup" => Some(Role::RadioGroup),
        "region" => Some(Role::Region),
        "row" => Some(Role::Row),
        "rowgroup" => Some(Role::RowGroup),
        "rowheader" => Some(Role::RowHeader),
        "search" => Some(Role::Search),
        "searchbox" => Some(Role::SearchInput),
        "slider" => Some(Role::Slider),
        "spinbutton" => Some(Role::SpinButton),
        "status" => Some(Role::Status),
        "switch" => Some(Role::Switch),
        "tab" => Some(Role::Tab),
        "table" => Some(Role::Table),
        "tablist" => Some(Role::TabList),
        "tabpanel" => Some(Role::TabPanel),
        "term" => Some(Role::Term),
        "textbox" => Some(Role::TextInput),
        "timer" => Some(Role::Timer),
        "toolbar" => Some(Role::Toolbar),
        "tooltip" => Some(Role::Tooltip),
        "tree" => Some(Role::Tree),
        "treeitem" => Some(Role::TreeItem),
        _ => None,
    }
}
