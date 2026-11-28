use serde_json::{Map, Value};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

pub fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/"))
}

pub fn read_config(path: &Path) -> Value {
    let text = fs::read_to_string(path).unwrap_or_default();
    match serde_json::from_str::<Value>(&text) {
        Ok(value) if value.is_object() => value,
        _ => {
            serde_json::json!({"default_root": text.trim(), "recent_roots": [], "copy_base64_images_enabled": false})
        }
    }
}

pub fn recent_roots(config: &Value) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let values = config
        .get("recent_roots")
        .and_then(Value::as_array)
        .into_iter()
        .flatten();
    for raw in config.get("default_root").into_iter().chain(values) {
        if let Some(path) = raw
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .and_then(|s| Path::new(s).canonicalize().ok())
            .filter(|p| p.is_dir())
        {
            if !roots.contains(&path) {
                roots.push(path);
            }
        }
        if roots.len() == 35 {
            break;
        }
    }
    roots
}

pub fn remember_root(path: &Path, root: &Path) -> io::Result<()> {
    let _lock = lock(path)?;
    let mut config = read_config(path);
    let root = root.canonicalize()?;
    if !root.is_dir() {
        return Err(io::Error::other("Root is not a directory"));
    }
    let mut recent = recent_roots(&config);
    recent.retain(|p| p != &root);
    recent.insert(0, root.clone());
    recent.truncate(35);
    config["default_root"] = serde_json::json!(root);
    config["recent_roots"] = serde_json::json!(recent);
    atomic_json(path, &config)
}

pub fn atomic_json(path: &Path, value: &Value) -> io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| io::Error::other("Missing parent"))?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer_pretty(&mut file, value)?;
    file.write_all(b"\n")?;
    file.as_file().sync_all()?;
    file.persist(path).map_err(|e| e.error)?;
    Ok(())
}

fn lock(path: &Path) -> io::Result<File> {
    let mut name = path.as_os_str().to_os_string();
    name.push(".lock");
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(PathBuf::from(name))?;
    file.lock()?;
    Ok(file)
}

pub fn files(path: &Path) -> Map<String, Value> {
    let value = fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .unwrap_or(Value::Null);
    value
        .get("files")
        .unwrap_or(&value)
        .as_object()
        .cloned()
        .unwrap_or_default()
}

pub fn update_entry(path: &Path, name: &str, value: Option<Value>) -> io::Result<()> {
    let _lock = lock(path)?;
    let mut data = files(path);
    if let Some(value) = value {
        data.insert(name.to_owned(), value);
    } else {
        data.remove(name);
    }
    if data.is_empty() {
        match fs::remove_file(path) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        Ok(())
    } else {
        atomic_json(path, &serde_json::json!({"files":data}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recent_root_merge_preserves_settings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        let a = dir.path().join("a");
        let b = dir.path().join("b");
        fs::create_dir(&a).unwrap();
        fs::create_dir(&b).unwrap();
        atomic_json(
            &path,
            &serde_json::json!({"copy_base64_images_enabled":true,"unknown_setting":42}),
        )
        .unwrap();
        remember_root(&path, &a).unwrap();
        remember_root(&path, &b).unwrap();
        remember_root(&path, &a).unwrap();
        let cfg = read_config(&path);
        assert_eq!(recent_roots(&cfg), vec![a, b]);
        assert_eq!(cfg["copy_base64_images_enabled"], true);
        assert_eq!(cfg["unknown_setting"], 42);
    }
    #[test]
    fn merge_and_remove() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(".mdexplore-views.json");
        update_entry(&path, "a.md", Some(serde_json::json!(1))).unwrap();
        update_entry(&path, "b.md", Some(serde_json::json!(2))).unwrap();
        update_entry(&path, "a.md", None).unwrap();
        assert_eq!(files(&path).len(), 1);
        assert_eq!(files(&path)["b.md"], 2);
    }
}
