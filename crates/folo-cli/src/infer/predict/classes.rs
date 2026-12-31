//! `folo predict --classes`: class names and ids looked up in the loaded model.

use std::collections::BTreeSet;

use crate::bench::usage_err;
use crate::output::CliError;

/// Longer class tables are cut short in messages.
const SHOWN_CLASSES: usize = 20;

/// The sorted class ids of `list`, or `None` without `--classes`. An entry is a name in any letter case, an id,
/// `name:NAME` or `id:N`, as in `folo label set`.
pub(crate) fn resolve_classes(list: &[String], names: &[String]) -> Result<Option<Vec<u32>>, CliError> {
    if list.is_empty() {
        return Ok(None);
    }
    let ids = list.iter().map(|entry| resolve(entry.trim(), names)).collect::<Result<BTreeSet<_>, _>>()?;
    Ok(Some(ids.into_iter().collect()))
}

fn resolve(entry: &str, names: &[String]) -> Result<u32, CliError> {
    usage_if!(entry.is_empty(), "--classes has an empty entry; separate names or ids by single commas");
    let by_name = |name: &str| {
        let exact = names.iter().position(|n| n == name);
        exact.or_else(|| names.iter().position(|n| n.eq_ignore_ascii_case(name)))
    };
    let by_id = |id: &str| id.parse::<usize>().ok().filter(|&id| id < names.len());
    let (name, id) = match entry.split_once(':').map(|(kind, value)| (kind.trim(), value.trim())) {
        Some(("name", name)) => (by_name(name), None),
        Some(("id", id)) => (None, by_id(id)),
        _ => (by_name(entry), by_id(entry)),
    };
    match (name, id) {
        (Some(name), Some(id)) if name != id => Err(usage_err(format!(
            "--classes `{entry}` is both the id of `{}` and the name of class {name}",
            names[id]
        ))
        .hint(format!("write `id:{id}` or `id:{name}`"))),
        (Some(class), _) | (None, Some(class)) => Ok(class as u32),
        (None, None) => Err(usage_err(format!("--classes `{entry}` is not a class of this model"))
            .hint(format!("its classes: {}", class_list(names)))),
    }
}

fn class_list(names: &[String]) -> String {
    let shown: Vec<_> =
        names.iter().take(SHOWN_CLASSES).enumerate().map(|(i, n)| format!("{i} {n}")).collect();
    match names.len().saturating_sub(SHOWN_CLASSES) {
        0 => shown.join(", "),
        more => format!("{}, and {more} more (ids up to {})", shown.join(", "), names.len() - 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::ExitCode;

    fn strings(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn names_and_ids_resolve_to_sorted_unique_ids() {
        let names = strings(&["person", "traffic light", "Car", "car", "7"]);
        for (list, want) in [
            (&["2", "0"][..], &[0, 2][..]),
            (&["PERSON", " 0 ", "id:0", "name:person"], &[0]),
            // The exact spelling wins over another letter case.
            (&["car"], &[3]),
            (&["Car"], &[2]),
            (&["CAR"], &[2]),
            (&["Traffic Light", "4"], &[1, 4]),
            // No class has id 7, so this can only be the name.
            (&["7"], &[4]),
            (&["name:7", "id: 1"], &[1, 4]),
        ] {
            assert_eq!(resolve_classes(&strings(list), &names).unwrap().unwrap(), want, "{list:?}");
        }
        assert_eq!(resolve_classes(&[], &names).unwrap(), None);
    }

    #[test]
    fn unknown_empty_and_ambiguous_entries_are_usage_errors() {
        let names = strings(&["circle", "0"]);
        for (entry, message, hint) in [
            ("square", "`square` is not a class", "0 circle, 1 0"),
            ("2", "`2` is not a class", "0 circle, 1 0"),
            ("-1", "`-1` is not a class", "0 circle"),
            ("id:circle", "`id:circle` is not a class", "0 circle"),
            ("name:1", "`name:1` is not a class", "0 circle"),
            (" ", "empty entry", ""),
            ("0", "both the id of `circle` and the name of class 1", "`id:0` or `id:1`"),
        ] {
            let e = resolve_classes(&strings(&["circle", entry]), &names).unwrap_err();
            assert_eq!((e.exit, e.code.as_str()), (ExitCode::Usage, "usage"), "{entry}");
            assert!(e.message.contains(message), "{}", e.message);
            assert!(e.hint.unwrap_or_default().contains(hint), "{entry}");
        }
        let many: Vec<_> = (0..80).map(|i| format!("class {i}")).collect();
        let hint = resolve_classes(&strings(&["dog"]), &many).unwrap_err().hint.unwrap();
        assert!(hint.ends_with("19 class 19, and 60 more (ids up to 79)"), "{hint}");
    }
}
