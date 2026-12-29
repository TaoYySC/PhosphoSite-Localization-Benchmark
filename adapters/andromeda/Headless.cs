// Compatibility for legacy GUI notifications; this smoke runner has no GUI.
namespace System.Windows.Forms {
    public static class MessageBox { public static void Show(string value) { System.Console.Error.WriteLine(value); } }
    public static class Application { public static string ExecutablePath { get { return System.Environment.ProcessPath; } } }
}
// Only DeserializeObject is called by legacy Tables. Workflow/rules helpers are unused.
namespace Xml {
    public static class XmlSerialization {
        public static object DeserializeObject(string path, System.Type type) {
            using (var stream = System.IO.File.OpenRead(path))
            using (var reader = new System.Xml.XmlTextReader(stream))
                return new System.Xml.Serialization.XmlSerializer(type).Deserialize(reader);
        }
    }
}
